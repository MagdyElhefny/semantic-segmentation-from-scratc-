"""
utils/training.py
Training and validation utilities
"""

import time
import torch
import torch.nn as nn

from .metrics import compute_pixel_accuracy, compute_mean_iou


def train_one_epoch(model, loader, optimizer, loss_fn, device):
    """Train for one epoch"""
    model.train()
    total_loss, total_acc = 0.0, 0.0
    n_batches = len(loader)
    
    for batch_idx, (images, masks) in enumerate(loader):
        images, masks = images.to(device), masks.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs, masks)
        loss.backward()
        optimizer.step()
        
        preds = outputs.argmax(dim=1)
        acc = compute_pixel_accuracy(preds, masks)
        
        total_loss += loss.item()
        total_acc += acc
        
        if (batch_idx + 1) % 10 == 0:
            print(f"    Batch {batch_idx+1}/{n_batches} | loss={loss.item():.4f} | acc={acc:.4f}")
    
    return total_loss / n_batches, total_acc / n_batches


@torch.no_grad()
def validate(model, loader, loss_fn, device, num_classes):
    """Validate on validation set"""
    model.eval()
    total_loss, total_acc, total_iou = 0.0, 0.0, 0.0
    n_batches = len(loader)
    
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        outputs = model(images)
        loss = loss_fn(outputs, masks)
        
        preds = outputs.argmax(dim=1)
        total_acc += compute_pixel_accuracy(preds, masks)
        total_iou += compute_mean_iou(preds, masks, num_classes)
        total_loss += loss.item()
    
    return total_loss / n_batches, total_acc / n_batches, total_iou / n_batches


def compute_class_weights(loader, num_classes, device, max_batches=None):
    """Compute class weights for imbalanced classes"""
    class_pixel_counts = torch.zeros(num_classes, dtype=torch.float64)
    
    for batch_idx, (_, masks) in enumerate(loader):
        for cls in range(num_classes):
            class_pixel_counts[cls] += (masks == cls).sum().item()
        
        if max_batches and (batch_idx + 1) >= max_batches:
            break
    
    total_pixels = class_pixel_counts.sum()
    missing_mask = class_pixel_counts == 0
    class_pixel_counts_safe = torch.clamp(class_pixel_counts, min=1.0)
    
    weights = total_pixels / (num_classes * class_pixel_counts_safe)
    weights[missing_mask] = 0.0
    
    present_weights = weights[~missing_mask]
    if len(present_weights) > 0 and present_weights.mean() > 0:
        weights = weights / present_weights.mean()
    
    return weights.float().to(device)