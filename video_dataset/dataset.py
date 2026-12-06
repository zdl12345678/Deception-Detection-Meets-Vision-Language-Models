#!/usr/bin/env python

import os, sys
from typing import Optional
import av
from numpy.random import randint
import io
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from .transform import create_random_augment, random_resized_crop,resized_crop

class VideoDataset(torch.utils.data.Dataset):

    def __init__(
        self, list_path: str, data_root: str,
        num_spatial_views: int, num_temporal_views: int, random_sample: bool,
        num_frames: int, sampling_rate: int, spatial_size: int,
        mean: torch.Tensor, std: torch.Tensor,
        auto_augment: Optional[str] = None, interpolation: str = 'bicubic',
        mirror: bool = False,
    ):
        self.data_root = data_root
        self.interpolation = interpolation
        self.spatial_size = spatial_size

        self.mean, self.std = mean, std
        self.num_frames, self.sampling_rate = num_frames, sampling_rate

        if random_sample:
            assert num_spatial_views == 1 and num_temporal_views == 1
            self.random_sample = True
            self.mirror = mirror
            self.auto_augment = auto_augment
        else:
            assert auto_augment is None and not mirror
            self.random_sample = False
            self.num_temporal_views = num_temporal_views
            self.num_spatial_views = num_spatial_views

        print(f"Trying to open file at: {list_path}")
        with open(list_path) as f:
            self.data_list = f.read().splitlines()


    def __len__(self):
        return len(self.data_list)
    

    def __getitem__(self, idx):
        line = self.data_list[idx]
        path, label = line.rsplit(maxsplit=1)
        path = os.path.join(self.data_root, path)
        label = int(label)
        frames = {}
        file_names = sorted(os.listdir(path))
        frame_indices = []
        # 遍历文件夹中的每个文件
        # for file_name in file_names:
        #     # 构造文件的完整路径
        #     file_path = os.path.join(path, file_name)
        #     # 检查文件扩展名是否为图像文件
        #     if file_name.endswith(('.png', '.jpg', '.jpeg')):
        #         # 打开图像
        #         image = Image.open(file_path)
        #         # 假设文件名中有数字（如 frame_0001.png），通过文件名提取帧的索引
        #         frame_index = int(file_name.split('.')[0].split('_')[-1])  # 获取文件名中的帧序号
        #         frames[frame_index] = image
        # # 按照帧的索引顺序排序
        # frames = [frames[k] for k in sorted(frames.keys())]

        for file_name in file_names:
            if file_name.endswith(('.png', '.jpg', '.jpeg')):
                # 假设文件名中有数字（如 frame_0001.png），通过文件名提取帧的索引
                frame_index = int(file_name.split('.')[0].split('_')[-1])  # 获取文件名中的帧序号
                frame_indices.append(frame_index)
                frames[frame_index] = file_name  # 记录文件路径和帧的索引

        # 按照帧的索引排序
        frame_indices.sort()

        num_frames = len(frames)
        if num_frames == 0:
            raise RuntimeError(f'No image frames found in: {path}')

        if self.random_sample:
            frame_idx = self._get_train_indices(num_frames)
            frames = [np.array(Image.open(os.path.join(path, frames[frame_indices[x]]))) for x in frame_idx]
            #frames = [np.array(frames[x].convert('RGB')) for x in frame_idx]
            frames = torch.as_tensor(np.stack(frames)).float() / 255.

            if self.auto_augment is not None:
                aug_transform = create_random_augment(
                    input_size=(frames.size(1), frames.size(2)),
                    auto_augment=self.auto_augment,
                    interpolation=self.interpolation,
                )
                frames = frames.permute(0, 3, 1, 2) # T, C, H, W
                frames = [transforms.ToPILImage()(frames[i]) for i in range(frames.size(0))]
                frames = aug_transform(frames)
                frames = torch.stack([transforms.ToTensor()(img) for img in frames])
                frames = frames.permute(0, 2, 3, 1)

            frames = (frames - self.mean) / self.std
            frames = frames.permute(3, 0, 1, 2) # C, T, H, W
            frames = resized_crop(
                frames, self.spatial_size, self.spatial_size,
            )
            
        else:
            frames = [np.array(Image.open(os.path.join(path, frames[frame_indices[x]]))) for x in
                      range(num_frames)]
            #frames = [np.array(x.convert('RGB')) for x in frames]
            frames = torch.as_tensor(np.stack(frames))
            frames = frames.float() / 255.

            frames = (frames - self.mean) / self.std
            frames = frames.permute(3, 0, 1, 2) # C, T, H, W
            
            if frames.size(-2) < frames.size(-1):
                new_width = frames.size(-1) * self.spatial_size // frames.size(-2)
                new_height = self.spatial_size
            else:
                new_height = frames.size(-2) * self.spatial_size // frames.size(-1)
                new_width = self.spatial_size
            frames = torch.nn.functional.interpolate(
                frames, size=(new_height, new_width),
                mode='bilinear', align_corners=False,
            )

            frames = self._generate_spatial_crops(frames)
            frames = sum([self._generate_temporal_crops(x) for x in frames], [])
            if len(frames) > 1:
                frames = torch.stack(frames)

        return frames, label


    def _generate_temporal_crops(self, frames):
        seg_len = (self.num_frames - 1) * self.sampling_rate + 1
        if frames.size(1) < seg_len:
            frames = torch.cat([frames, frames[:, -1:].repeat(1, seg_len - frames.size(1), 1, 1)], dim=1)
        slide_len = frames.size(1) - seg_len

        crops = []
        for i in range(self.num_temporal_views):
            if self.num_temporal_views == 1:
                st = slide_len // 2
            else:
                st = round(slide_len / (self.num_temporal_views - 1) * i)

            crops.append(frames[:, st: st + self.num_frames * self.sampling_rate: self.sampling_rate])
        
        return crops


    def _generate_spatial_crops(self, frames):
        if self.num_spatial_views == 1:
            assert min(frames.size(-2), frames.size(-1)) >= self.spatial_size
            h_st = (frames.size(-2) - self.spatial_size) // 2
            w_st = (frames.size(-1) - self.spatial_size) // 2
            h_ed, w_ed = h_st + self.spatial_size, w_st + self.spatial_size
            return [frames[:, :, h_st: h_ed, w_st: w_ed]]

        elif self.num_spatial_views == 3:
            assert min(frames.size(-2), frames.size(-1)) == self.spatial_size
            crops = []
            margin = max(frames.size(-2), frames.size(-1)) - self.spatial_size
            for st in (0, margin // 2, margin):
                ed = st + self.spatial_size
                if frames.size(-2) > frames.size(-1):
                    crops.append(frames[:, :, st: ed, :])
                else:
                    crops.append(frames[:, :, :, st: ed])
            return crops
        
        else:
            raise NotImplementedError()

    def _get_train_indices(self, num_frames):
        """
        根据视频总帧数，计算出每个段的起始帧的索引。
        将视频划分为 num_segments 段，每段采样 duration 帧。

        参数：
            num_frames (int): 视频的总帧数

        返回：
            np.ndarray: 每个段的起始位置（采样帧的起始索引）
        """
        # 计算每个分段的平均持续时间
        average_duration = num_frames // self.num_frames

        if average_duration > 0:
            # 如果每个段的平均持续时间大于 0，计算每个段的偏移量
            offsets = np.multiply(list(range(self.num_frames)), average_duration) + randint(average_duration,
                                                                                              size=self.num_frames)
        elif num_frames > self.num_frames:
            # 如果帧数足够多，随机选择段的起始位置
            offsets = np.sort(randint(num_frames, size=self.num_frames))
        else:
            # 如果视频帧数比分段数还少，直接从头开始，填充不足的段
            offsets = np.pad(np.array(list(range(num_frames))), (0, self.num_frames - num_frames), 'edge')

        return offsets

    def _random_sample_frame_idx(self, len):
        frame_indices = []

        if self.sampling_rate < 0: # tsn sample
            seg_size = (len - 1) / self.num_frames
            for i in range(self.num_frames):
                start, end = round(seg_size * i), round(seg_size * (i + 1))
                frame_indices.append(np.random.randint(start, end + 1))
        elif self.sampling_rate * (self.num_frames - 1) + 1 >= len:
            for i in range(self.num_frames):
                frame_indices.append(i * self.sampling_rate if i * self.sampling_rate < len else frame_indices[-1])
        else:
            start = np.random.randint(len - self.sampling_rate * (self.num_frames - 1))
            frame_indices = list(range(start, start + self.sampling_rate * self.num_frames, self.sampling_rate))

        return frame_indices


class DummyDataset(torch.utils.data.Dataset):

    def __init__(self, list_path: str, num_frames: int, num_views: int, spatial_size: int):
        with open(list_path) as f:
            self.len = len(f.read().splitlines())
        self.num_frames = num_frames
        self.num_views = num_views
        self.spatial_size = spatial_size

    def __len__(self):
        return self.len

    def __getitem__(self, _):
        shape = [3, self.num_frames, self.spatial_size, self.spatial_size]
        if self.num_views != 1:
            shape = [self.num_views] + shape
        return torch.zeros(shape), 0
