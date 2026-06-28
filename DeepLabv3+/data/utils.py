"""
data/utils.py
Visualization and analysis utilities
"""

import numpy as np
import torch
import matplotlib.pyplot as plt


def denormalize_image(image_tensor):
    """Remove ImageNet normalization for display"""
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = image_tensor.permute(1, 2, 0).cpu().numpy()
    img = (img * std + mean).clip(0, 1)
    return img


def class_mask_to_rgb(class_mask, colors):
    """Convert class mask to RGB image"""
    if torch.is_tensor(class_mask):
        class_mask = class_mask.cpu().numpy()
    return colors[class_mask]


def visualize_batch(images, masks, colors, class_names=None, 
                    num_samples=4, save_path=None):
    """Visualize a batch of images and masks"""
    num_samples = min(num_samples, images.shape[0])
    
    fig, axes = plt.subplots(num_samples, 2, figsize=(10, 4 * num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, 2)
    
    for i in range(num_samples):
        img_display = denormalize_image(images[i])
        mask_display = class_mask_to_rgb(masks[i], colors)
        
        axes[i, 0].imshow(img_display)
        axes[i, 0].set_title(f"Image #{i}")
        axes[i, 0].axis("off")
        
        axes[i, 1].imshow(mask_display)
        axes[i, 1].set_title(f"Mask #{i}")
        axes[i, 1].axis("off")
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches="tight")
        print(f"Saved visualization to: {save_path}")
    plt.show()
    plt.close()


def print_batch_class_summary(masks, class_names):
    """Print class distribution in a batch"""
    unique, counts = torch.unique(masks, return_counts=True)
    total_pixels = masks.numel()
    
    print(f"{'Index':<10} {'Class Name':<20} {'Count':<15} {'%':<10}")
    print("-" * 60)
    for idx, count in zip(unique.tolist(), counts.tolist()):
        name = class_names[idx] if idx < len(class_names) else "?"
        pct = 100 * count / total_pixels
        print(f"{idx:<10} {name:<20} {count:<15} {pct:.2f}%")