import torch.distributed as dist
import torch.nn
import torch.optim
import math
import numpy as np
from model import *
from imp_subnet import *
import config as c
from datasets import *
from memorybank import *
from image_cropping import *
from image_stitching import *
from torch.utils.data import DataLoader
import warnings
import os
import torch.multiprocessing as mp
import modules.Unet_common as common


warnings.filterwarnings("ignore")

def gauss_noise(shape):
    noise = torch.zeros(shape).cuda()
    for i in range(noise.shape[0]):
        noise[i] = torch.randn(noise[i].shape).cuda()

    return noise

def computePSNR(origin, pred):
    origin = np.array(origin)
    origin = origin.astype(np.float32)
    pred = np.array(pred)
    pred = pred.astype(np.float32)
    mse = np.mean((origin / 1.0 - pred / 1.0) ** 2)

    if mse < 1.0e-10:
        return 100

    if mse > 1.0e15:
        return -100

    return 10 * math.log10(255.0 ** 2 / mse)


def l2_loss(target, original):
    loss_fn = torch.nn.MSELoss(reduce=True, size_average=False)
    loss = loss_fn(target, original)
    return loss


def low_frequency_loss(ll_input, gt_input):
    loss_fn = torch.nn.L1Loss(reduce=True, size_average=False)
    loss = loss_fn(ll_input, gt_input)
    return loss


def get_parameter_number(net):
    total_num = sum(p.numel() for p in net.parameters())
    trainable_num = sum(p.numel() for p in net.parameters() if p.requires_grad)
    return {'Total': total_num, 'Trainable': trainable_num}


def load(name, net, optim):
    state_dicts = torch.load(name)
    network_state_dict = {k: v for k, v in state_dicts['net'].items() if 'tmp_var' not in k}
    net.module.load_state_dict(network_state_dict)
    try:
        optim.load_state_dict(state_dicts['opt'])
    except:
        print('Cannot load optimizer for some reason or other')


def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12356'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup():
    dist.destroy_process_group()


def main_worker(rank, world_size):
    setup(rank, world_size)
    net1 = Model1()
    
    device = torch.device("cuda", rank)
    net1.to(device)
    init_model(net1)
    net1 = nn.parallel.DistributedDataParallel(net1, device_ids=[torch.cuda.current_device()])
    net1 = torch.nn.DataParallel(net1, device_ids=c.device_ids)
    para1 = get_parameter_number(net1)
    if rank == 0:
        print(para1)
    params_trainable1 = (list(filter(lambda p: p.requires_grad, net1.parameters())))
    optim1 = torch.optim.Adam(params_trainable1, lr=c.lr, betas=c.betas, eps=1e-6, weight_decay=c.weight_decay)
    weight_scheduler1 = torch.optim.lr_scheduler.StepLR(optim1, c.weight_step, gamma=c.gamma)

    train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset, shuffle=True)
    val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=c.shuffle_val)

    dwt = common.DWT()
    iwt = common.IWT()

    # Training data loader
    trainloader = DataLoader(
        train_dataset,
        batch_size=c.batch_size,
        pin_memory=True,
        num_workers=1,
        drop_last=True,
        sampler=train_sampler
    )
    # Test data loader
    valloader = DataLoader(
        val_dataset,
        batch_size=c.batchsize_val,
        pin_memory=True,
        num_workers=1,
        drop_last=True,
        sampler=val_sampler
    )

    if c.train_next:
        load(c.MODEL_PATH2 + c.suffix_load + '_1.pt', net1, optim1)

    if c.pretrain:
        load(c.PRETRAIN_PATH2 + c.suffix_pretrain + '_1.pt', net1, optim1)

    torch.autograd.set_detect_anomaly(True)
    for i_epoch in range(c.epochs):
        i_epoch = i_epoch + c.trained_epoch + 1
        trainloader.sampler.set_epoch(i_epoch)
        loss_total = []
        net1.train()
        print(i_epoch)
        
        for i_batch, data in enumerate(trainloader):
            for key in data:
                data[key] = data[key].to(device)     

            cover = data['video'][:data['video'].shape[0] // 2]
            secret_1 = data['image'][:data['image'].shape[0] // 2]
            secret_2 = data['image'][data['image'].shape[0] // 2 : 2 * (data['image'].shape[0] // 2)]

            cover_cpu = cover.cpu()
            secret_1_cpu = secret_1.cpu()
            secret_2_cpu = secret_2.cpu()
            
            secret_patches_1 = sliding_window_crop(secret_1_cpu)
            secret_patches_2 = sliding_window_crop(secret_2_cpu)
            secret_patches = secret_patches_1 + secret_patches_2
            
            # for patch in secret_patches:
            #     print(patch.shape)

            #select
            memory_bank = MemoryBank()
            memory_bank.init_features(cover_cpu, secret_patches)
            cover_selected = memory_bank.get_cover()
            cover_selected = cover_selected.to(device)
            secret_input = torch.cat(secret_patches, dim = 0)
            secret_input = secret_input.to(device)
            
            cover_selected_dwt = dwt(cover_selected)
            secret_input_dwt = dwt(secret_input)

            input_n_gauss =  gauss_noise(secret_input_dwt.shape)

            output_dwt = net1(torch.cat((cover_selected_dwt, secret_input_dwt, input_n_gauss), 1))
            output_stego_dwt = output_dwt.narrow(1, 0, 4 * c.channels_in)
            
            output_stego = iwt(output_stego_dwt)
            
            output_z_gauss = gauss_noise(secret_input_dwt.shape)
            output_k_gauss = gauss_noise(secret_input_dwt.shape)
            
            rev_dwt = net1(torch.cat((output_stego_dwt, output_z_gauss, output_k_gauss), 1), rev=True)
            rev_secret_dwt = rev_dwt.narrow(1, 4 * c.channels_in, 4 * c.channels_in)
            rev_secret = iwt(rev_secret_dwt)
            
            h_loss = l2_loss(output_stego.cuda(), cover_selected.cuda())
            r_loss = l2_loss(rev_secret.cuda(), secret_input.cuda())

            total_loss = c.lamda_reconstruction_1 * h_loss + c.lamda_guide_1 * r_loss

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(net1.parameters(), max_norm=1.0)
            optim1.step()

            optim1.zero_grad()

            loss_total.append(total_loss.item())
            
        epoch_losses = np.mean(np.array(loss_total))
        epoch_losses = torch.tensor([epoch_losses.item()]).cuda(rank)
        dist.all_reduce(epoch_losses)
        mean_epoch_loss = epoch_losses.item() / dist.get_world_size()
        if rank == 0:
            print(f"[{i_epoch}/{c.epochs}], total: {mean_epoch_loss}")

        if c.single_device and i_epoch % c.val_freq == 0:
            with torch.no_grad():
                psnr_s1 = []
                psnr_s2 = []
                psnr_c = []
                net1.eval()
                for x in valloader:
                    for key in x:
                        x[key] = x[key].to(device)
                        
                    cover = x['video'][:x['video'].shape[0] // 2]  # channels = 3
                    secret_1 = x['image'][:x['image'].shape[0] // 2]
                    secret_2 = x['image'][x['image'].shape[0] // 2 : 2 * (x['image'].shape[0] // 2)]
                    
                    cover_cpu = cover.cpu()
                    secret_1_cpu = secret_1.cpu()
                    secret_2_cpu = secret_2.cpu()
                    secret_patches_1 = sliding_window_crop(secret_1_cpu)
                    secret_patches_2 = sliding_window_crop(secret_2_cpu)
                    secret_patches = secret_patches_1 + secret_patches_2
                    
                    #select
                    memory_bank = MemoryBank()
                    memory_bank.init_features(cover_cpu, secret_patches)
                    cover_selected = memory_bank.get_cover()
                    cover_selected = cover_selected.to(device)
                    
                    secret_input = torch.cat(secret_patches, dim = 0)
                    secret_input = secret_input.to(device)

                    cover_selected_dwt = dwt(cover_selected)
                    secret_input_dwt = dwt(secret_input)

                    input_n_gauss =  gauss_noise(secret_input_dwt.shape)       

                    output_dwt = net1(torch.cat((cover_selected_dwt, secret_input_dwt, input_n_gauss), 1))
                    output_stego_dwt = output_dwt.narrow(1, 0, 4 * c.channels_in)
                    
                    output_stego = iwt(output_stego_dwt)
                    
                    output_z_gauss = gauss_noise(secret_input_dwt.shape)
                    output_k_gauss = gauss_noise(secret_input_dwt.shape)
                    
                    rev_dwt = net1(torch.cat((output_stego_dwt, output_z_gauss, output_k_gauss), 1), rev=True)
                    rev_output_dwt = rev_dwt.narrow(1, 4 * c.channels_in, 4 * c.channels_in)
                    rev_output = iwt(rev_output_dwt)
                    
                    split_size = [c.batch_size // 2] * 8
                    rev_secret_patches = torch.split(rev_output, split_size, 0)
                    
                    rev_secret_patches_1 = rev_secret_patches[:c.patches_len]
                    rev_secret_patches_2 = rev_secret_patches[c.patches_len : 2 * c.patches_len]
                    
                    center_crop = transforms.CenterCrop(size=(c.window_size, c.window_size))
                    rev_secret_list_1 = []
                    rev_secret_list_2 = []
                    for img in rev_secret_patches_1:
                        resized_img = center_crop(img)
                        rev_secret_list_1.append(resized_img)
                    rev_secret_1 = stitch_images(rev_secret_list_1)
                    
                    for img in rev_secret_patches_2:
                        resized_img = center_crop(img)
                        rev_secret_list_2.append(resized_img)
                    rev_secret_2 = stitch_images(rev_secret_list_2)
                    
                    reveal_1_255 = rev_secret_1.cpu().numpy().squeeze() * 255
                    secret_1_255 = secret_1.cpu().numpy().squeeze() * 255

                    reveal_2_255 = rev_secret_2.cpu().numpy().squeeze() * 255
                    secret_2_255 = secret_2.cpu().numpy().squeeze() * 255
                    
                    cover_selected_255 = cover_selected.cpu().numpy().squeeze() * 255
                    stego_255 = output_stego.cpu().numpy().squeeze() * 255

                    psnr_temp_s1 = computePSNR(reveal_1_255, secret_1_255)
                    psnr_s1.append(psnr_temp_s1)

                    psnr_temp_s2 = computePSNR(reveal_2_255, secret_2_255)
                    psnr_s2.append(psnr_temp_s2)
                    
                    psnr_temp_c = computePSNR(stego_255, cover_selected_255)
                    psnr_c.append(psnr_temp_c)

                psnr_s1 = torch.tensor([np.mean(np.array(psnr_s1)).item()]).cuda(rank)
                psnr_s2 = torch.tensor([np.mean(np.array(psnr_s2)).item()]).cuda(rank)
                psnr_c = torch.tensor([np.mean(np.array(psnr_c)).item()]).cuda(rank)
                dist.all_reduce(psnr_s1)
                dist.all_reduce(psnr_s2)
                dist.all_reduce(psnr_c)
                mean_s1 = psnr_s1.item() / dist.get_world_size()
                mean_s2 = psnr_s2.item() / dist.get_world_size()
                mean_c = psnr_c.item() / dist.get_world_size()
                if rank == 0:
                    print(f"[validation] psnr_c: {mean_c} psnr_s1: {mean_s1} psnr_s2: {mean_s2}")

        if i_epoch > 0 and (i_epoch % c.SAVE_freq) == 0 and rank == 0:
            torch.save({'opt': optim1.state_dict(),
                        'net': net1.module.state_dict()}, c.MODEL_PATH2 + 'model_checkpoint_%.5i_1' % i_epoch + '.pt')
        weight_scheduler1.step()
    if dist.get_rank() == 0:
        torch.save({'opt': optim1.state_dict(), 'net': net1.module.state_dict()}, c.MODEL_PATH2 + 'model_2' + '.pt')

    dist.barrier()
    cleanup()

if __name__ == "__main__":
    world_size = 1
    mp.spawn(main_worker, args=(world_size, ), nprocs=world_size, join=True)