"""
data/dataloader.py
Build DataLoaders automatically
"""

import os
import numpy as np
import torch
from torch.utils.data import DataLoader
import albumentations as A

from .dataset import (
    CamVidDataset, find_camvid_root, find_split_dirs, 
    find_class_dict_csv, load_class_dict
)


def get_imagenet_preprocessing():
    """ImageNet normalization for pretrained encoders"""
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    
    def preprocess(image):
        return (image - mean) / std
    
    return preprocess


def get_train_augmentations(void_class_index: int = 0):
    """Data augmentations for training"""
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=10, p=0.5, border_mode=0, 
                 fill=0, fill_mask=void_class_index),
        A.RandomBrightnessContrast(brightness_limit=0.2, 
                                   contrast_limit=0.2, p=0.5),
        A.GaussNoise(p=0.2),
    ])


def build_camvid_dataloaders(
    search_root: str = "/kaggle/input",
    image_size: tuple = (256, 256),
    batch_size: int = 8,
    num_workers: int = 2,
    use_augmentation: bool = True,
):
    """Build all DataLoaders automatically"""
    
    camvid_root = find_camvid_root(search_root)
    class_dict_csv = find_class_dict_csv(camvid_root)
    
    colors, class_names = load_class_dict(class_dict_csv)
    
    # Find Void class index for augmentation padding
    void_class_index = class_names.index("Void") if "Void" in class_names else 0
    
    # Preprocessing
    preprocessing_fn = get_imagenet_preprocessing()
    
    # Train augmentations
    train_aug = get_train_augmentations(void_class_index) if use_augmentation else None
    
    loaders = {}
    datasets = {}
    
    for split, shuffle in [("train", True), ("val", False), ("test", False)]:
        try:
            images_dir, masks_dir = find_split_dirs(camvid_root, split)
        except FileNotFoundError as e:
            print(f"Warning: {e}")
            continue
        
        # Augmentation only for training
        split_aug = train_aug if split == "train" else None
        
        ds = CamVidDataset(
            images_dir=images_dir,
            masks_dir=masks_dir,
            class_dict_csv=class_dict_csv,
            image_size=image_size,
            preprocessing_fn=preprocessing_fn,
            augmentations=split_aug,
        )
        
        datasets[split] = ds
        loaders[split] = DataLoader(
            ds, batch_size=batch_size, shuffle=shuffle, 
            num_workers=num_workers, pin_memory=True
        )
        
        aug_status = "with augmentation" if split_aug else "without augmentation"
        print(f"[{split}] {len(ds)} samples ({aug_status})")
    
    return loaders, datasets, class_dict_csv