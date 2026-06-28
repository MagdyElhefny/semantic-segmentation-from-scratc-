"""
utils/metrics.py
Evaluation metrics
"""

import numpy as np
import torch


def compute_pixel_accuracy(preds, targets):
    """Compute pixel accuracy"""
    correct = (preds == targets).sum().item()
    total = targets.numel()
    return correct / total if total > 0 else 0.0


def compute_per_class_iou(preds, targets, num_classes):
    """Compute IoU per class"""
    ious = {}
    preds_flat = preds.view(-1)
    targets_flat = targets.view(-1)
    
    for cls in range(num_classes):
        pred_mask = preds_flat == cls
        target_mask = targets_flat == cls
        
        if target_mask.sum().item() == 0:
            continue
        
        intersection = (pred_mask & target_mask).sum().item()
        union = (pred_mask | target_mask).sum().item()
        iou = intersection / union if union > 0 else 0.0
        ious[cls] = iou
    
    return ious


def compute_mean_iou(preds, targets, num_classes):
    """Compute mean IoU (over classes present)"""
    ious = compute_per_class_iou(preds, targets, num_classes)
    return np.mean(list(ious.values())) if ious else 0.0


def compute_iou_per_class_from_loader(model, loader, device, num_classes):
    """Compute IoU for each class over entire dataset"""
    model.eval()
    ious_per_class = {cls: [] for cls in range(num_classes)}
    
    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu()
            
            batch_ious = compute_per_class_iou(preds, masks, num_classes)
            for cls, iou in batch_ious.items():
                ious_per_class[cls].append(iou)
    
    # Average IoU per class
    avg_ious = {}
    for cls, ious in ious_per_class.items():
        if ious:
            avg_ious[cls] = np.mean(ious)
    
    return avg_ious