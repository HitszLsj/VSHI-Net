import cv2
import numpy as np
import torchvision
import torch

def stitch_images(patches):
    batch_size, channel, _, _ = patches[0].shape
    stitched_image = torch.zeros((batch_size, channel, 128, 128), device='cuda')
    positions = [
        (0, 0), (0, 64),      
        (64, 0), (64, 64)    
    ]

    for i, (y, x) in enumerate(positions):
        current_max = torch.maximum(stitched_image[:, :, y:y+64, x:x+64], patches[i])
        stitched_image[:, :, y:y+64, x:x+64] = current_max

    return stitched_image
