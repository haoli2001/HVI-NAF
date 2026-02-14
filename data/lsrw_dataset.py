"""LSRW数据集加载器。

LSRW数据集包含Nikon和Sony两个子集，此加载器支持动态获取图像数量。
"""
import os
import random
import torch
import torch.utils.data as data
import numpy as np
from os.path import join
from os import listdir
from data.util import is_image_file, load_img
from torchvision import transforms as t


class LSRWDatasetFromFolder(data.Dataset):
    """LSRW数据集加载器，动态获取图像数量。

    与LOLDatasetFromFolder不同，此类在初始化时获取图像列表，
    在__len__中动态返回实际图像数量，避免硬编码。

    Attributes:
        data_dir: 数据集根目录，包含low和high子目录
        transform: 图像变换操作
        norm: 归一化变换（当前未使用）
        low_filenames: 低光照图像路径列表
    """

    def __init__(self, data_dir, transform=None):
        """初始化LSRW数据集。

        Args:
            data_dir: 数据集根目录路径
            transform: 可选的图像变换操作
        """
        super(LSRWDatasetFromFolder, self).__init__()
        self.data_dir = data_dir
        self.transform = transform
        self.norm = t.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

        # 动态获取图像列表（只在初始化时执行一次）
        low_dir = join(data_dir, 'low')
        self.low_filenames = sorted(
            [join(low_dir, x) for x in listdir(low_dir) if is_image_file(x)]
        )

    def __getitem__(self, index):
        """获取指定索引的图像对。

        Args:
            index: 图像索引

        Returns:
            tuple: (低光照图像, 正常光照图像, 低光照文件名, 正常光照文件名)
        """
        high_dir = join(self.data_dir, 'high')
        high_filenames = sorted(
            [join(high_dir, x) for x in listdir(high_dir) if is_image_file(x)]
        )

        im1 = load_img(self.low_filenames[index])
        im2 = load_img(high_filenames[index])

        _, file1 = os.path.split(self.low_filenames[index])
        _, file2 = os.path.split(high_filenames[index])

        # 使用相同的随机种子确保low和high图像执行相同的变换
        seed = random.randint(1, 1000000)
        seed = np.random.randint(seed)
        if self.transform:
            random.seed(seed)
            torch.manual_seed(seed)
            im1 = self.transform(im1)
            random.seed(seed)
            torch.manual_seed(seed)
            im2 = self.transform(im2)

        return im1, im2, file1, file2

    def __len__(self):
        """返回数据集中图像的数量。

        Returns:
            int: 低光照图像的数量
        """
        return len(self.low_filenames)
