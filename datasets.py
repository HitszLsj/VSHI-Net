import glob
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import config as c
from natsort import natsorted
import skvideo.io
import numpy as np
import torchvision.transforms as T
import torch
import cv2
import os
import matplotlib.image as mpimg

def to_rgb(image):
    rgb_image = Image.new("RGB", image.size)
    rgb_image.paste(image)
    return rgb_image


class Hinet_Dataset(Dataset):
    def __init__(self, transforms_=None, mode="train", clip_len=c.clip_len, clip_height=c.clip_height,
                 clip_width=c.clip_width):  # mode: train/val

        self.transforms = transforms_
        self.mode = mode
        self.clip_len = clip_len
        self.clip_height = clip_height
        self.clip_width = clip_width
        if self.mode == 'train':
            # train
            self.videofiles = sorted(glob.glob(c.VIDEO_TRAIN_PATH + "/*"))
            self.imagefiles = natsorted(sorted(glob.glob(c.TRAIN_PATH_IMAGENET + "/*." + 'JPEG'))) # Imagenet
            
        else:
            # test
            self.videofiles = sorted(glob.glob(c.VIDEO_VAL_PATH + "/*"))
            self.imagefiles = sorted(glob.glob(c.VAL_PATH_IMAGENET + "/*." + 'JPEG')) # Imagenet
    
    def __getitem__(self, index):
        try:

            image = Image.open(self.imagefiles[index])
            image = to_rgb(image)
            image = self.transforms(image)
            
            video = skvideo.io.vread(self.videofiles[index])

            time_index = np.random.randint(video.shape[0] - self.clip_len + 1)
            height_index = np.random.randint(video.shape[1] - self.clip_height + 1)
            width_index = np.random.randint(video.shape[2] - self.clip_width + 1)

            video = video[time_index:time_index + self.clip_len, height_index:height_index + self.clip_height,
                    width_index:width_index + self.clip_width, :]

            video=video/255

            video = torch.from_numpy(np.transpose(video, [3, 0, 1, 2]))  # 转(C,N,H,W) 并toTensor
            # video = torch.cat(video.unbind(1), 0)  # (C*N,H,W)
            
            data = {'video': video.float(), 'image': image}
            return data  
        
            # return video.float()  # (C*N,H,W) (24,128,128)
        except:
            return self.__getitem__(index + 1)

    def __len__(self):
        return min(len(self.videofiles), len(self.imagefiles))


transform = T.Compose([
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),
    T.RandomCrop(c.cropsize),
    T.ToTensor()
])

transform_val = T.Compose([
    T.CenterCrop(c.cropsize_val_imagenet),
    T.ToTensor(),
])

transform_test = T.Compose([
    T.CenterCrop(c.cropsize_test_imagenet),
    T.ToTensor(),
])


train_dataset = Hinet_Dataset(transforms_=transform, mode="train", clip_len=c.clip_len, clip_height=c.clip_height, clip_width=c.clip_width)
val_dataset = Hinet_Dataset(transforms_=transform_val, mode="val", clip_len=c.clip_len, clip_height=c.clip_height, clip_width=c.clip_width)
test_dataset = Hinet_Dataset(transforms_=transform_test, mode="test", clip_len=c.clip_len, clip_height=c.clip_height, clip_width=c.clip_width)

testloader = DataLoader(
    Hinet_Dataset(transforms_=transform_val, mode="test"),
    batch_size=c.batchsize_test,
    shuffle=c.shuffle_test,
    pin_memory=False,
    num_workers=1,
    drop_last=True
)
