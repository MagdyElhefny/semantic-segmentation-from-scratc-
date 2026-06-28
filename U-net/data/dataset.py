"""
data/dataset.py
CamVid Dataset with auto-discovery of paths
"""

import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import albumentations as A


def find_camvid_root(search_root: str = "/kaggle/input") -> str:
    """Automatically find CamVid dataset root path"""
    matches = glob.glob(os.path.join(search_root, "**", "class_dict.csv"), recursive=True)
    if not matches:
        raise FileNotFoundError(f"class_dict.csv not found in {search_root}")
    camvid_root = os.path.dirname(matches[0])
    print(f"Found CamVid at: {camvid_root}")
    return camvid_root


def find_split_dirs(camvid_root: str, split_name: str):
    """Find image and mask directories for a given split"""
    all_dirs = [d for d in os.listdir(camvid_root) 
                if os.path.isdir(os.path.join(camvid_root, d))]
    
    images_dir, masks_dir = None, None
    
    for d in all_dirs:
        d_lower = d.lower()
        if d_lower == split_name.lower():
            images_dir = os.path.join(camvid_root, d)
        elif d_lower == f"{split_name.lower()}_labels":
            masks_dir = os.path.join(camvid_root, d)
    
    if images_dir is None or masks_dir is None:
        raise FileNotFoundError(
            f"Could not find '{split_name}' and '{split_name}_labels' folders in {camvid_root}"
        )
    
    return images_dir, masks_dir


def find_class_dict_csv(camvid_root: str) -> str:
    """Find class_dict.csv file"""
    matches = glob.glob(os.path.join(camvid_root, "class_dict.csv"))
    if not matches:
        matches = glob.glob(os.path.join(camvid_root, "**", "class_dict.csv"), recursive=True)
    if not matches:
        raise FileNotFoundError(f"class_dict.csv not found in {camvid_root}")
    return matches[0]


def load_class_dict(csv_path: str):
    """Load class colors and names from CSV"""
    import pandas as pd
    df = pd.read_csv(csv_path)
    colors = df[["r", "g", "b"]].values.astype(np.uint8)
    class_names = df["name"].tolist()
    return colors, class_names


def rgb_mask_to_class_mask(rgb_mask: np.ndarray, colors: np.ndarray) -> np.ndarray:
    """Convert RGB mask to class indices"""
    h, w, _ = rgb_mask.shape
    flat_mask = rgb_mask.reshape(-1, 3)
    diff = np.abs(flat_mask[:, None, :].astype(np.int32) - colors[None, :, :].astype(np.int32))
    distance = diff.sum(axis=2)
    class_indices = distance.argmin(axis=1)
    return class_indices.reshape(h, w)


def detect_mask_suffix(images_dir: str, masks_dir: str) -> str:
    """Detect the suffix used in mask filenames"""
    image_files = sorted([f for f in os.listdir(images_dir) 
                          if f.lower().endswith((".png", ".jpg", ".jpeg"))])
    if not image_files:
        raise FileNotFoundError(f"No images found in {images_dir}")
    
    sample_name, ext = os.path.splitext(image_files[0])
    mask_files = set(os.listdir(masks_dir))
    
    for suffix in ["_L", "_label", "_mask", ""]:
        candidate = f"{sample_name}{suffix}{ext}"
        if candidate in mask_files:
            print(f"Detected mask suffix: '{suffix}'")
            return suffix
    
    raise FileNotFoundError(f"Could not determine mask naming pattern in {masks_dir}")


class CamVidDataset(Dataset):
    """CamVid Dataset for semantic segmentation"""
    
    def __init__(self, images_dir, masks_dir, class_dict_csv,
                 mask_suffix=None, image_size=(256, 256),
                 preprocessing_fn=None, augmentations=None):
        
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.image_size = image_size
        self.preprocessing_fn = preprocessing_fn
        self.augmentations = augmentations
        
        self.colors, self.class_names = load_class_dict(class_dict_csv)
        self.num_classes = len(self.class_names)
        
        self.image_files = sorted([
            f for f in os.listdir(images_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ])
        
        self.mask_suffix = mask_suffix or detect_mask_suffix(images_dir, masks_dir)
    
    def __len__(self):
        return len(self.image_files)
    
    def _get_mask_filename(self, image_filename):
        name, ext = os.path.splitext(image_filename)
        return f"{name}{self.mask_suffix}{ext}"
    
    def __getitem__(self, idx):
        image_filename = self.image_files[idx]
        mask_filename = self._get_mask_filename(image_filename)
        
        # Load image
        image_path = os.path.join(self.images_dir, image_filename)
        image = Image.open(image_path).convert("RGB")
        image = image.resize(self.image_size, Image.BILINEAR)
        image = np.array(image, dtype=np.float32) / 255.0
        
        # Load mask
        mask_path = os.path.join(self.masks_dir, mask_filename)
        mask = Image.open(mask_path).convert("RGB")
        mask = mask.resize(self.image_size, Image.NEAREST)
        mask = np.array(mask, dtype=np.uint8)
        class_mask = rgb_mask_to_class_mask(mask, self.colors)
        
        # Apply augmentations (applied together to image and mask)
        if self.augmentations is not None:
            image_uint8 = (image * 255).astype(np.uint8)
            augmented = self.augmentations(image=image_uint8, mask=class_mask)
            image = augmented["image"].astype(np.float32) / 255.0
            class_mask = augmented["mask"]
        
        # Apply preprocessing (ImageNet normalization)
        if self.preprocessing_fn:
            image = self.preprocessing_fn(image)
        
        return (
            torch.from_numpy(image.transpose(2, 0, 1)).float(),
            torch.from_numpy(class_mask).long()
        )