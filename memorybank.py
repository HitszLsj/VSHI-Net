import numpy as np
import cv2
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

# 使用预训练的ResNet进行视频帧特征提取
class VideoFeatureExtractor(nn.Module):
    def __init__(self):
        super(VideoFeatureExtractor, self).__init__()
        self.model = models.resnet18(pretrained=True).eval()  # 使用ResNet-18模型
        self.model.fc = nn.Identity()  # 去掉最后的全连接层

    def forward(self, x):
        with torch.no_grad():
            return self.model(x)

# 使用预训练的ResNet进行图像特征提取
class ImageFeatureExtractor(nn.Module):
    def __init__(self):
        super(ImageFeatureExtractor, self).__init__()
        self.model = models.resnet18(pretrained=True).eval()  # 使用ResNet-18模型
        self.model.fc = nn.Identity()  # 去掉最后的全连接层

    def forward(self, x):
        with torch.no_grad():
            return self.model(x)

class MemoryBank:
    def __init__(self):
        self.secret_features = []
        self.frame_features = []
        self.frames = []
        self.image_model = ImageFeatureExtractor()
        self.video_model = VideoFeatureExtractor()
        
    def init_features(self, cover, secret_patches):
        # 将视频帧特征和帧数据添加到frames和frame_features中
        # 将每个batch中的视频帧逐帧存储 
        batch_size, channels, num_frames, height, width = cover.shape 
        for b in range(batch_size): 
            batch_frames = [] # 每个batch中的所有帧 
            for n in range(num_frames): 
                frame = cover[b, :, n, :, :] # 取出每个 batch 中的第 n 帧 
                batch_frames.append(frame) # 保存每一帧 
                
            self.frames.append(batch_frames) # 将每个batch的所有帧保存到self.frames中
        self.frame_features = self.get_video_feat(cover.detach().numpy())  # 提取视频的特征

        self.secret_features = self.get_image_feat(secret_patches)  # 提取并存储图像特征

    def get_image_feat(self, patches):
        """提取每个 patch 的特征"""
        # 假设 patches 是一个包含 4 个张量的列表，每个张量形状为 (B, C, H_patch, W_patch)
    
        # 获取批次大小和 patch 数量
        batch_size = patches[0].shape[0]  # 批量大小
        num_patches = len(patches)  # patch 数量，假设为 4

        # 初始化特征列表
        patch_features = []

        # 遍历每个 batch
        for b in range(batch_size):
            # 初始化当前 batch 的特征列表
            batch_features = []

            # 遍历每个 patch
            for patch in patches:
                # 提取当前 batch 的 patch
                patch_tensor = patch[b].unsqueeze(0)  # 形状变为 (1, C, H_patch, W_patch)

                # 使用模型提取特征
                feat = self.image_model(patch_tensor).detach().numpy().flatten()  # 得到 (512,) 特征

                # 将特征添加到当前 batch 的特征列表
                batch_features.append(feat)

            # 将当前 batch 的所有 patch 特征添加到总的特征列表
            patch_features.append(batch_features)

        return patch_features  # 返回一个长度为 B 的 list，每个元素是长度为 4 的 list，每个元素是 512 维的特征
    
    def get_video_feat(self, video):
        """提取视频帧特征"""
        features = []
        batch_size, channels, num_frames, height, width = video.shape  # (B, C, N, H, W)

        for b in range(batch_size):
            batch_features = []  # 用于存储第 b 个 batch 的 8 帧特征

            # 遍历每一帧，提取特征
            for n in range(num_frames):
                frame = video[b, :, n, :, :]  # 选取第 b 个 batch 的第 n 帧
                frame_tensor = torch.tensor(frame, dtype=torch.float32).unsqueeze(0)  # (C, H, W) -> (1, C, H, W)
                feat = self.video_model(frame_tensor).detach().numpy().flatten()  # 得到 (512,) 特征
                batch_features.append(feat)  # 每帧提取的特征存入该batch中

            features.append(batch_features)  # 将第 b 个 batch 的 8 帧特征存储下来

        return features  # 返回长度为 batch_size 的list，其中每个元素是长度为8的list（8帧特征）

        
    def get_cover(self):
        """获取当前选择的最佳封面帧"""
    
        # 获取 batch_size，secret_feature 的长度就是 batch_size
        batch_size = len(self.secret_features)
        matched_frames = []
        # 遍历每个 batch 的 secret_feature 和 frame_features
        for i in range(batch_size):
            best_frame_indices = []
            selected_indices = set()
            for secret_feature in self.secret_features[i]:
                secret_feature = secret_feature.reshape(1, -1)  # 取出第 i 个 batch 的 secret 特征，形状为 (1, 512)
        
                similarities = []
        
                # 对每一帧进行相似度计算，frame_features[i] 是该 batch 中 8 帧的特征
                for j, frame_feature in enumerate(self.frame_features[i]):  
                    if j in selected_indices:
                        similarities.append(-np.inf)
                        
                    else: 
                        frame_feature = frame_feature.reshape(1, -1)  # 当前帧特征，形状为 (1, 512)
                        similarity = cosine_similarity(secret_feature, frame_feature)  # 计算相似度
                        similarities.append(similarity)
                    
                # 找到当前 batch 相似度最高的帧
                best_frame_index = np.argmax(similarities)
                best_frame_indices.append(best_frame_index)
                selected_indices.add(best_frame_index)

            matched_frames.extend([self.frames[i][idx] for idx in best_frame_indices])

        matched_frames_tensor = torch.stack(matched_frames)
        return matched_frames_tensor
    

    def get_cover_test(self):
        batch_size = len(self.secret_features)
        all_matched_frames = []   # 存储所有匹配的帧
        all_best_indices = []     # 存储所有匹配的索引
        
        for i in range(batch_size):
            best_frame_indices = []  # 存储当前batch的最佳帧索引
            selected_indices = set()
            
            # 遍历当前batch的每个secret特征
            for secret_feature in self.secret_features[i]:
                secret_feature = secret_feature.reshape(1, -1)
                
                similarities = []
                # 遍历当前batch的所有帧特征
                for j, frame_feature in enumerate(self.frame_features[i]):
                    if j in selected_indices:
                        similarities.append(-np.inf)
                    else:
                        frame_feature = frame_feature.reshape(1, -1)
                        similarity = cosine_similarity(secret_feature, frame_feature)
                        similarities.append(similarity)
                
                # 获取当前最佳的未选择帧索引
                best_frame_index = np.argmax(similarities)
                best_frame_indices.append(best_frame_index)
                selected_indices.add(best_frame_index)
            
            # 收集当前batch的结果
            all_best_indices.extend(best_frame_indices)
            all_matched_frames.extend([self.frames[i][idx] for idx in best_frame_indices])
        
        # 将结果列表转换为张量返回
        matched_frames_tensor = torch.stack(all_matched_frames)
        return matched_frames_tensor, all_best_indices
