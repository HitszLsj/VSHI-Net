import torch
from datasets import *
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2
import config as C
import torch.nn.functional as F
import datasets

def sliding_window_crop(image):
    height, width = image.shape[2], image.shape[3]
    window_height, window_width = c.window_size, c.window_size
    vertical_stride, horizontal_stride = c.stride, c.stride
    cropped_images = []
    pad_amount = 32
    
    for y in range(0, height - window_height + 1, vertical_stride):
        for x in range(0, width - window_width + 1, horizontal_stride):
            cropped_image = image[:, :, y:y+window_height, x:x+window_width]
            padded_image = F.pad(cropped_image, (pad_amount, pad_amount, pad_amount, pad_amount), mode='constant')
            cropped_images.append(padded_image)
    
    return cropped_images
