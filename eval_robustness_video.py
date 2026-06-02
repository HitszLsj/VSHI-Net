import argparse
import importlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn
from torch.utils.data import Dataset

import config as c
import modules.Unet_common as common
from datasets import Hinet_Dataset, transform_val
from memorybank import MemoryBank
from model import Model1, init_model


def normalize_state_dict(raw_state):
    state_dict = {}
    for k, v in raw_state.items():
        if "tmp_var" in k:
            continue
        if k.startswith("module."):
            k = k[len("module.") :]
        state_dict[k] = v
    return state_dict


def load_ckpt_to_model(model, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    target = model.module if hasattr(model, "module") else model
    target.load_state_dict(normalize_state_dict(checkpoint["net"]))
    return model


def resolve_latest_checkpoint(glob_pattern):
    candidates = sorted(Path(p) for p in Path("/").glob(glob_pattern.lstrip("/")))
    if not candidates:
        return None
    return str(candidates[-1])


def clear_project_modules():
    conflict_prefixes = [
        "config",
        "model",
        "memorybank",
        "modules",
        "UNet",
        "RNet",
        "hinet",
        "invblock",
        "denseblock",
        "rrdb_denselayer",
        "imp_subnet",
    ]
    to_delete = []
    for key in list(sys.modules.keys()):
        for prefix in conflict_prefixes:
            if key == prefix or key.startswith(prefix + "."):
                to_delete.append(key)
                break
    for key in to_delete:
        del sys.modules[key]


def import_from_project(project_dir, module_name):
    project_dir = str(project_dir)
    clear_project_modules()
    sys.path.insert(0, project_dir)
    try:
        return importlib.import_module(module_name)
    finally:
        if sys.path and sys.path[0] == project_dir:
            sys.path.pop(0)


def compute_psnr(origin, pred):
    origin = np.array(origin).astype(np.float32)
    pred = np.array(pred).astype(np.float32)
    mse = np.mean((origin - pred) ** 2)
    if mse < 1.0e-10:
        return 100.0
    return 10 * math.log10((255.0 ** 2) / mse)


def gauss_noise(shape, device):
    return torch.randn(shape, device=device)


def load_model(checkpoint_path, device):
    net = Model1().to(device)
    init_model(net)
    net = torch.nn.DataParallel(net, device_ids=c.device_ids)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    net.module.load_state_dict(normalize_state_dict(checkpoint["net"]))
    net.eval()
    return net


def tensor_video_to_frames(video_tensor):
    # video_tensor: (1, 3, T, H, W), values in [0,1]
    frames = video_tensor[0].permute(1, 2, 3, 0).detach().cpu().numpy()
    frames = np.clip(frames * 255.0, 0, 255).astype(np.uint8)
    return frames


def tensor_images_to_frames(image_tensor):
    # image_tensor: (N, 3, H, W), values in [0,1]
    imgs = image_tensor.permute(0, 2, 3, 1).detach().cpu().numpy()
    imgs = np.clip(imgs * 255.0, 0, 255).astype(np.uint8)
    return imgs


def frames_to_tensor_images(frames, device):
    # frames: (N, H, W, 3) uint8
    arr = torch.from_numpy(frames.astype(np.float32) / 255.0).permute(0, 3, 1, 2).contiguous()
    return arr.to(device)


def save_frames_as_images(frames, frame_dir):
    frame_dir.mkdir(parents=True, exist_ok=True)
    for idx, frame in enumerate(frames):
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(frame_dir / f"frame_{idx:04d}.png"), bgr)


def encode_video_from_frames(frame_dir, output_video_path, fps, crf):
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found. Please install ffmpeg before running this script.")
    cmd = [
        "ffmpeg",
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(frame_dir / "frame_%04d.png"),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        str(output_video_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def decode_video_to_frames(video_path):
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(rgb)
    cap.release()
    if not frames:
        raise RuntimeError(f"Failed to decode frames from video: {video_path}")
    return np.stack(frames, axis=0)


def apply_interference(frames, noise_sigma=4.0, blur_kernel=3):
    # frames: (T, H, W, 3), uint8
    output = frames.astype(np.float32)
    if noise_sigma > 0:
        noise = np.random.normal(0.0, noise_sigma, size=output.shape).astype(np.float32)
        output = output + noise
    output = np.clip(output, 0, 255).astype(np.uint8)
    if blur_kernel >= 3 and blur_kernel % 2 == 1:
        blurred = []
        for f in output:
            blurred.append(cv2.GaussianBlur(f, (blur_kernel, blur_kernel), 0))
        output = np.stack(blurred, axis=0)
    return output


def infer_selected_indices(cover, cover_selected):
    # cover: (1, 3, T, H, W), cover_selected: (N, 3, H, W)
    cover_frames = cover[0].permute(1, 0, 2, 3)  # (T, 3, H, W)
    indices = []
    for i in range(cover_selected.shape[0]):
        sel = cover_selected[i].unsqueeze(0)  # (1, 3, H, W)
        mse = ((cover_frames - sel) ** 2).mean(dim=(1, 2, 3))
        indices.append(int(torch.argmin(mse).item()))
    return indices


class IndexedDataset(Dataset):
    def __init__(self):
        self.dataset = Hinet_Dataset(
            transforms_=transform_val,
            mode="val",
            clip_len=c.clip_len,
            clip_height=c.clip_height,
            clip_width=c.clip_width,
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[index]


def build_sample(dataset, index, num_secrets):
    base = dataset[index]
    cover = base["video"].unsqueeze(0)
    secrets = []
    for i in range(num_secrets):
        sec_idx = (index + i) % len(dataset)
        sec = dataset[sec_idx]["image"].unsqueeze(0)
        secrets.append(sec)
    return cover, secrets


def make_attacked_video_and_extract_selected(
    cover,
    stego_selected,
    selected_indices,
    sample_dir,
    fps,
    crf,
    noise_sigma,
    blur_kernel,
    device,
):
    cover_frames = tensor_video_to_frames(cover)
    stego_frames_selected = tensor_images_to_frames(stego_selected)
    stego_frames = cover_frames.copy()
    for i, frame_idx in enumerate(selected_indices):
        if i >= stego_frames_selected.shape[0]:
            break
        if frame_idx >= stego_frames.shape[0]:
            continue
        stego_frames[frame_idx] = stego_frames_selected[i]

    raw_frames_dir = sample_dir / "raw_stego_frames"
    compressed_frames_dir = sample_dir / "compressed_frames"
    attacked_frames_dir = sample_dir / "attacked_frames"
    raw_video = sample_dir / "stego_raw.mp4"
    compressed_video = sample_dir / "stego_compressed.mp4"
    attacked_video = sample_dir / "stego_attacked.mp4"
    sample_dir.mkdir(parents=True, exist_ok=True)

    save_frames_as_images(stego_frames, raw_frames_dir)
    encode_video_from_frames(raw_frames_dir, raw_video, fps=fps, crf=0)
    encode_video_from_frames(raw_frames_dir, compressed_video, fps=fps, crf=crf)

    compressed_frames = decode_video_to_frames(compressed_video)
    save_frames_as_images(compressed_frames, compressed_frames_dir)
    attacked_frames = apply_interference(
        compressed_frames,
        noise_sigma=noise_sigma,
        blur_kernel=blur_kernel,
    )
    save_frames_as_images(attacked_frames, attacked_frames_dir)
    encode_video_from_frames(attacked_frames_dir, attacked_video, fps=fps, crf=crf)

    attacked_decoded = decode_video_to_frames(attacked_video)
    chosen = []
    for frame_idx in selected_indices:
        if frame_idx >= attacked_decoded.shape[0]:
            frame_idx = attacked_decoded.shape[0] - 1
        chosen.append(attacked_decoded[frame_idx])
    chosen = np.stack(chosen, axis=0)
    return frames_to_tensor_images(chosen, device)


def save_single_secret_results(sample_dir, secret_tensor, recovered_tensor):
    original_secret_u8 = tensor_images_to_frames(secret_tensor)
    recovered_secret_u8 = tensor_images_to_frames(recovered_tensor)
    psnr = compute_psnr(original_secret_u8[0], recovered_secret_u8[0])
    cv2.imwrite(
        str(sample_dir / "secret_original_1.png"),
        cv2.cvtColor(original_secret_u8[0], cv2.COLOR_RGB2BGR),
    )
    cv2.imwrite(
        str(sample_dir / "secret_recovered_1.png"),
        cv2.cvtColor(recovered_secret_u8[0], cv2.COLOR_RGB2BGR),
    )
    return psnr


def run_single_eval(
    model_name,
    checkpoint_path,
    num_secrets,
    dataset,
    out_root,
    num_samples,
    fps,
    crf,
    noise_sigma,
    blur_kernel,
    device,
):
    dwt = common.DWT()
    iwt = common.IWT()
    net = load_model(checkpoint_path, device)

    model_out = out_root / model_name
    model_out.mkdir(parents=True, exist_ok=True)
    sample_metrics = []

    for sample_idx in range(num_samples):
        cover, secret_list = build_sample(dataset, sample_idx, num_secrets)
        cover = cover.to(device)
        secret_list = [s.to(device) for s in secret_list]

        # Frame selection by memory bank
        memory_bank = MemoryBank()
        memory_bank.init_features(cover.cpu(), [s.cpu() for s in secret_list])
        cover_selected, selected_indices = memory_bank.get_cover_test()
        cover_selected = cover_selected.to(device)

        secret_input = torch.cat(secret_list, dim=0).to(device)
        secret_input_dwt = dwt(secret_input)
        cover_selected_dwt = dwt(cover_selected)

        with torch.no_grad():
            embed_noise = gauss_noise(secret_input_dwt.shape, device)
            output_dwt = net(torch.cat((cover_selected_dwt, secret_input_dwt, embed_noise), dim=1))
            stego_dwt = output_dwt.narrow(1, 0, 4 * c.channels_in)
            stego_selected = iwt(stego_dwt)

        # Build stego video clip by replacing selected frames
        cover_frames = tensor_video_to_frames(cover)
        stego_frames_selected = tensor_images_to_frames(stego_selected)
        stego_frames = cover_frames.copy()
        for i, frame_idx in enumerate(selected_indices[:num_secrets]):
            if frame_idx >= stego_frames.shape[0]:
                continue
            stego_frames[frame_idx] = stego_frames_selected[i]

        sample_dir = model_out / f"sample_{sample_idx:03d}"
        raw_frames_dir = sample_dir / "raw_stego_frames"
        compressed_frames_dir = sample_dir / "compressed_frames"
        attacked_frames_dir = sample_dir / "attacked_frames"
        raw_video = sample_dir / "stego_raw.mp4"
        compressed_video = sample_dir / "stego_compressed.mp4"
        attacked_video = sample_dir / "stego_attacked.mp4"
        sample_dir.mkdir(parents=True, exist_ok=True)

        save_frames_as_images(stego_frames, raw_frames_dir)
        encode_video_from_frames(raw_frames_dir, raw_video, fps=fps, crf=0)
        encode_video_from_frames(raw_frames_dir, compressed_video, fps=fps, crf=crf)

        compressed_frames = decode_video_to_frames(compressed_video)
        save_frames_as_images(compressed_frames, compressed_frames_dir)
        attacked_frames = apply_interference(
            compressed_frames,
            noise_sigma=noise_sigma,
            blur_kernel=blur_kernel,
        )
        save_frames_as_images(attacked_frames, attacked_frames_dir)
        encode_video_from_frames(attacked_frames_dir, attacked_video, fps=fps, crf=crf)

        # Decode attacked video and extract secrets
        attacked_decoded = decode_video_to_frames(attacked_video)
        chosen = []
        for frame_idx in selected_indices[:num_secrets]:
            if frame_idx >= attacked_decoded.shape[0]:
                frame_idx = attacked_decoded.shape[0] - 1
            chosen.append(attacked_decoded[frame_idx])
        chosen = np.stack(chosen, axis=0)
        attacked_selected_tensor = frames_to_tensor_images(chosen, device)

        with torch.no_grad():
            attacked_selected_dwt = dwt(attacked_selected_tensor)
            rev_z = gauss_noise(attacked_selected_dwt.shape, device)
            rev_k = gauss_noise(attacked_selected_dwt.shape, device)
            rev_out = net(torch.cat((attacked_selected_dwt, rev_z, rev_k), dim=1), rev=True)
            rev_secret_dwt = rev_out.narrow(1, 4 * c.channels_in, 4 * c.channels_in)
            rev_secret = iwt(rev_secret_dwt)

        original_secret_u8 = tensor_images_to_frames(secret_input)
        recovered_secret_u8 = tensor_images_to_frames(rev_secret)
        psnrs = []
        for i in range(num_secrets):
            p = compute_psnr(original_secret_u8[i], recovered_secret_u8[i])
            psnrs.append(p)
            cv2.imwrite(
                str(sample_dir / f"secret_original_{i+1}.png"),
                cv2.cvtColor(original_secret_u8[i], cv2.COLOR_RGB2BGR),
            )
            cv2.imwrite(
                str(sample_dir / f"secret_recovered_{i+1}.png"),
                cv2.cvtColor(recovered_secret_u8[i], cv2.COLOR_RGB2BGR),
            )

        sample_metrics.append(
            {
                "sample_index": sample_idx,
                "selected_frame_indices": [int(x) for x in selected_indices[:num_secrets]],
                "psnr_per_secret": psnrs,
                "mean_psnr": float(np.mean(psnrs)),
            }
        )
        print(
            f"[{model_name}] sample {sample_idx} "
            f"mean_psnr={np.mean(psnrs):.4f}, psnr_each={psnrs}"
        )

    summary = {
        "model_name": model_name,
        "checkpoint": str(checkpoint_path),
        "num_samples": num_samples,
        "num_secrets": num_secrets,
        "attack": {
            "video_crf": crf,
            "noise_sigma": noise_sigma,
            "blur_kernel": blur_kernel,
        },
        "mean_psnr_overall": float(np.mean([m["mean_psnr"] for m in sample_metrics])),
        "samples": sample_metrics,
    }
    with open(model_out / "robustness_report.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[{model_name}] overall mean PSNR: {summary['mean_psnr_overall']:.4f}")


def run_deepmih_model1_eval(
    checkpoint_path,
    dataset,
    out_root,
    num_samples,
    fps,
    crf,
    noise_sigma,
    blur_kernel,
    device,
):
    deepmih_dir = Path("/home/u220110906/jupyterlab/deepmih")
    deepmih_model = import_from_project(deepmih_dir, "model")
    deepmih_mb = import_from_project(deepmih_dir, "memorybank")
    deepmih_common = import_from_project(deepmih_dir, "modules.Unet_common")

    dwt = deepmih_common.DWT()
    iwt = deepmih_common.IWT()
    net = deepmih_model.Model_1().to(device)
    deepmih_model.init_model(net)
    net = torch.nn.DataParallel(net, device_ids=c.device_ids)
    load_ckpt_to_model(net, checkpoint_path, device)
    net.eval()

    model_name = "DeepMIH"
    model_out = out_root / model_name
    model_out.mkdir(parents=True, exist_ok=True)
    sample_metrics = []

    for sample_idx in range(num_samples):
        cover, secret_list = build_sample(dataset, sample_idx, num_secrets=1)
        cover = cover.to(device)
        secret = secret_list[0].to(device)

        memory_bank = deepmih_mb.MemoryBank()
        memory_bank.init_features(cover.cpu(), secret.cpu())
        cover_selected = memory_bank.get_cover().to(device)
        selected_indices = infer_selected_indices(cover, cover_selected)

        with torch.no_grad():
            cover_selected_dwt = dwt(cover_selected)
            secret_dwt = dwt(secret)
            out = net(torch.cat((cover_selected_dwt, secret_dwt), dim=1))
            stego_dwt = out.narrow(1, 0, 4 * c.channels_in)
            stego_selected = iwt(stego_dwt)

        sample_dir = model_out / f"sample_{sample_idx:03d}"
        attacked_selected = make_attacked_video_and_extract_selected(
            cover=cover,
            stego_selected=stego_selected,
            selected_indices=selected_indices,
            sample_dir=sample_dir,
            fps=fps,
            crf=crf,
            noise_sigma=noise_sigma,
            blur_kernel=blur_kernel,
            device=device,
        )

        with torch.no_grad():
            attacked_dwt = dwt(attacked_selected)
            rev_noise = gauss_noise(attacked_dwt.shape, device)
            rev = net(torch.cat((attacked_dwt, rev_noise), dim=1), rev=True)
            rev_secret_dwt = rev.narrow(1, rev.shape[1] - 4 * c.channels_in, 4 * c.channels_in)
            recovered_secret = iwt(rev_secret_dwt)

        psnr = save_single_secret_results(sample_dir, secret, recovered_secret)
        sample_metrics.append(
            {
                "sample_index": sample_idx,
                "selected_frame_indices": [int(x) for x in selected_indices],
                "psnr_per_secret": [psnr],
                "mean_psnr": float(psnr),
            }
        )
        print(f"[{model_name}] sample {sample_idx} mean_psnr={psnr:.4f}")

    summary = {
        "model_name": model_name,
        "checkpoint": str(checkpoint_path),
        "num_samples": num_samples,
        "num_secrets": 1,
        "attack": {"video_crf": crf, "noise_sigma": noise_sigma, "blur_kernel": blur_kernel},
        "mean_psnr_overall": float(np.mean([m["mean_psnr"] for m in sample_metrics])),
        "samples": sample_metrics,
    }
    with open(model_out / "robustness_report.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[{model_name}] overall mean PSNR: {summary['mean_psnr_overall']:.4f}")


def run_isn1_eval(
    checkpoint_path,
    dataset,
    out_root,
    num_samples,
    fps,
    crf,
    noise_sigma,
    blur_kernel,
    device,
):
    isn_dir = Path("/home/u220110906/jupyterlab/isn_1")
    isn_model = import_from_project(isn_dir, "model")
    isn_mb = import_from_project(isn_dir, "memorybank")

    net = isn_model.Model().to(device)
    isn_model.init_model(net)
    net = torch.nn.DataParallel(net, device_ids=c.device_ids)
    load_ckpt_to_model(net, checkpoint_path, device)
    net.eval()

    model_name = "ISN"
    model_out = out_root / model_name
    model_out.mkdir(parents=True, exist_ok=True)
    sample_metrics = []

    for sample_idx in range(num_samples):
        cover, secret_list = build_sample(dataset, sample_idx, num_secrets=1)
        cover = cover.to(device)
        secret = secret_list[0].to(device)

        memory_bank = isn_mb.MemoryBank()
        memory_bank.init_features(cover.cpu(), secret.cpu())
        cover_selected = memory_bank.get_cover().to(device)
        selected_indices = infer_selected_indices(cover, cover_selected)

        with torch.no_grad():
            out = net(torch.cat((cover_selected, secret), dim=1))
            stego_selected = out[:, 0:3]
            z = out[:, 3:]

        sample_dir = model_out / f"sample_{sample_idx:03d}"
        attacked_selected = make_attacked_video_and_extract_selected(
            cover=cover,
            stego_selected=stego_selected,
            selected_indices=selected_indices,
            sample_dir=sample_dir,
            fps=fps,
            crf=crf,
            noise_sigma=noise_sigma,
            blur_kernel=blur_kernel,
            device=device,
        )

        with torch.no_grad():
            rev = net(torch.cat((attacked_selected, gauss_noise(z.shape, device)), dim=1), rev=True)
            recovered_secret = rev[:, 3:6]

        psnr = save_single_secret_results(sample_dir, secret, recovered_secret)
        sample_metrics.append(
            {
                "sample_index": sample_idx,
                "selected_frame_indices": [int(x) for x in selected_indices],
                "psnr_per_secret": [psnr],
                "mean_psnr": float(psnr),
            }
        )
        print(f"[{model_name}] sample {sample_idx} mean_psnr={psnr:.4f}")

    summary = {
        "model_name": model_name,
        "checkpoint": str(checkpoint_path),
        "num_samples": num_samples,
        "num_secrets": 1,
        "attack": {"video_crf": crf, "noise_sigma": noise_sigma, "blur_kernel": blur_kernel},
        "mean_psnr_overall": float(np.mean([m["mean_psnr"] for m in sample_metrics])),
        "samples": sample_metrics,
    }
    with open(model_out / "robustness_report.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[{model_name}] overall mean PSNR: {summary['mean_psnr_overall']:.4f}")


def run_udh_model1_eval(
    ckpt_hide,
    ckpt_reveal,
    dataset,
    out_root,
    num_samples,
    fps,
    crf,
    noise_sigma,
    blur_kernel,
    device,
):
    udh_dir = Path("/home/u220110906/jupyterlab/udh")
    udh_unet = import_from_project(udh_dir, "UNet")
    udh_rnet = import_from_project(udh_dir, "RNet")
    udh_mb = import_from_project(udh_dir, "memorybank")

    hide_net = udh_unet.UnetGenerator(
        input_nc=3,
        output_nc=3,
        num_downs=5,
        norm_layer=torch.nn.BatchNorm2d,
        output_function=torch.nn.Tanh,
    ).to(device)
    reveal_net = udh_rnet.RevealNet(
        input_nc=3,
        output_nc=3,
        nhf=64,
        norm_layer=torch.nn.BatchNorm2d,
        output_function=torch.nn.Sigmoid,
    ).to(device)
    hide_net = torch.nn.DataParallel(hide_net, device_ids=c.device_ids)
    reveal_net = torch.nn.DataParallel(reveal_net, device_ids=c.device_ids)
    load_ckpt_to_model(hide_net, ckpt_hide, device)
    load_ckpt_to_model(reveal_net, ckpt_reveal, device)
    hide_net.eval()
    reveal_net.eval()

    model_name = "UDH"
    model_out = out_root / model_name
    model_out.mkdir(parents=True, exist_ok=True)
    sample_metrics = []

    for sample_idx in range(num_samples):
        cover, secret_list = build_sample(dataset, sample_idx, num_secrets=1)
        cover = cover.to(device)
        secret = secret_list[0].to(device)

        memory_bank = udh_mb.MemoryBank()
        memory_bank.init_features(cover.cpu(), secret.cpu())
        cover_selected = memory_bank.get_cover().to(device)
        selected_indices = infer_selected_indices(cover, cover_selected)

        with torch.no_grad():
            secret_h = hide_net(secret)
            stego_selected = cover_selected + secret_h

        sample_dir = model_out / f"sample_{sample_idx:03d}"
        attacked_selected = make_attacked_video_and_extract_selected(
            cover=cover,
            stego_selected=stego_selected,
            selected_indices=selected_indices,
            sample_dir=sample_dir,
            fps=fps,
            crf=crf,
            noise_sigma=noise_sigma,
            blur_kernel=blur_kernel,
            device=device,
        )

        with torch.no_grad():
            recovered_secret = reveal_net(attacked_selected)

        psnr = save_single_secret_results(sample_dir, secret, recovered_secret)
        sample_metrics.append(
            {
                "sample_index": sample_idx,
                "selected_frame_indices": [int(x) for x in selected_indices],
                "psnr_per_secret": [psnr],
                "mean_psnr": float(psnr),
            }
        )
        print(f"[{model_name}] sample {sample_idx} mean_psnr={psnr:.4f}")

    summary = {
        "model_name": model_name,
        "checkpoint": {"hide": str(ckpt_hide), "reveal": str(ckpt_reveal)},
        "num_samples": num_samples,
        "num_secrets": 1,
        "attack": {"video_crf": crf, "noise_sigma": noise_sigma, "blur_kernel": blur_kernel},
        "mean_psnr_overall": float(np.mean([m["mean_psnr"] for m in sample_metrics])),
        "samples": sample_metrics,
    }
    with open(model_out / "robustness_report.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[{model_name}] overall mean PSNR: {summary['mean_psnr_overall']:.4f}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate robustness of demo_v2 stego models under compression and interference."
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        default=["model2", "model3"],
        choices=["model2", "model3", "deepmih", "isn_1", "udh"],
        help="Which checkpoints to evaluate.",
    )
    parser.add_argument(
        "--ckpt2",
        type=str,
        default=str(Path(c.MODEL_PATH2) / f"{c.suffix_load}_1.pt"),
        help="Checkpoint path for model2 (2-secret stage).",
    )
    parser.add_argument(
        "--ckpt3",
        type=str,
        default=str(Path(c.MODEL_PATH3) / f"{c.suffix_load}_3.pt"),
        help="Checkpoint path for model3 (3-secret stage).",
    )
    parser.add_argument(
        "--ckpt-deepmih1",
        type=str,
        default=None,
        help="Checkpoint path for deepmih model1 (_1.pt).",
    )
    parser.add_argument(
        "--ckpt-isn1",
        type=str,
        default=None,
        help="Checkpoint path for isn_1 model checkpoint (_1.pt).",
    )
    parser.add_argument(
        "--ckpt-udh-hide",
        type=str,
        default=None,
        help="Checkpoint path for udh model1 hideNet (_1.pt).",
    )
    parser.add_argument(
        "--ckpt-udh-reveal",
        type=str,
        default=None,
        help="Checkpoint path for udh model1 revealNet (_2.pt).",
    )
    parser.add_argument("--num-samples", type=int, default=10, help="How many samples to evaluate.")
    parser.add_argument("--fps", type=int, default=12, help="Output video FPS.")
    parser.add_argument("--crf", type=int, default=28, help="H.264 compression CRF.")
    parser.add_argument("--noise-sigma", type=float, default=4.0, help="Gaussian noise sigma.")
    parser.add_argument("--blur-kernel", type=int, default=3, help="Gaussian blur kernel (odd).")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path(c.MODEL_PATH3).parent / "robustness_eval"),
        help="Directory to save videos, recovered images, and report.",
    )
    args = parser.parse_args()

    if args.num_samples <= 0:
        raise ValueError("--num-samples must be > 0")
    if args.blur_kernel % 2 == 0 and args.blur_kernel > 0:
        raise ValueError("--blur-kernel must be odd")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dataset = IndexedDataset()
    num_samples = min(args.num_samples, len(dataset))
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"Using device: {device}")
    print(f"Evaluating {num_samples} samples")
    print(f"Output dir: {out_root}")

    if "model2" in args.targets:
        run_single_eval(
            model_name="VHNet*",
            checkpoint_path=args.ckpt2,
            num_secrets=2,
            dataset=dataset,
            out_root=out_root,
            num_samples=num_samples,
            fps=args.fps,
            crf=args.crf,
            noise_sigma=args.noise_sigma,
            blur_kernel=args.blur_kernel,
            device=device,
        )

    if "model3" in args.targets:
        run_single_eval(
            model_name="VSHI-Net",
            checkpoint_path=args.ckpt3,
            num_secrets=3,
            dataset=dataset,
            out_root=out_root,
            num_samples=num_samples,
            fps=args.fps,
            crf=args.crf,
            noise_sigma=args.noise_sigma,
            blur_kernel=args.blur_kernel,
            device=device,
        )

    if "deepmih" in args.targets:
        ckpt_deepmih = args.ckpt_deepmih1 or resolve_latest_checkpoint(
            "/home/u220110906/jupyterlab/deepmih/model/model_1/model_checkpoint_*_1.pt"
        )
        if not ckpt_deepmih:
            raise FileNotFoundError("No deepmih model1 checkpoint found.")
        run_deepmih_model1_eval(
            checkpoint_path=ckpt_deepmih,
            dataset=dataset,
            out_root=out_root,
            num_samples=num_samples,
            fps=args.fps,
            crf=args.crf,
            noise_sigma=args.noise_sigma,
            blur_kernel=args.blur_kernel,
            device=device,
        )

    if "isn_1" in args.targets:
        ckpt_isn = args.ckpt_isn1 or resolve_latest_checkpoint(
            "/home/u220110906/jupyterlab/isn_1/model/checkpoint_*_1.pt"
        )
        if not ckpt_isn:
            raise FileNotFoundError("No isn_1 checkpoint found.")
        run_isn1_eval(
            checkpoint_path=ckpt_isn,
            dataset=dataset,
            out_root=out_root,
            num_samples=num_samples,
            fps=args.fps,
            crf=args.crf,
            noise_sigma=args.noise_sigma,
            blur_kernel=args.blur_kernel,
            device=device,
        )

    if "udh" in args.targets:
        ckpt_udh_hide = args.ckpt_udh_hide or resolve_latest_checkpoint(
            "/home/u220110906/jupyterlab/udh/model/model_1/model_checkpoint_*_1.pt"
        )
        ckpt_udh_reveal = args.ckpt_udh_reveal or resolve_latest_checkpoint(
            "/home/u220110906/jupyterlab/udh/model/model_1/model_checkpoint_*_2.pt"
        )
        if not ckpt_udh_hide or not ckpt_udh_reveal:
            raise FileNotFoundError("No udh model1 hide/reveal checkpoints found.")
        run_udh_model1_eval(
            ckpt_hide=ckpt_udh_hide,
            ckpt_reveal=ckpt_udh_reveal,
            dataset=dataset,
            out_root=out_root,
            num_samples=num_samples,
            fps=args.fps,
            crf=args.crf,
            noise_sigma=args.noise_sigma,
            blur_kernel=args.blur_kernel,
            device=device,
        )


if __name__ == "__main__":
    main()
