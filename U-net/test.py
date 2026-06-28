"""
test.py
Testing script for evaluating the trained UNet model on CamVid
Loads the best model, runs inference on test/val set, and computes metrics
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from config.config import get_default_config
from data.dataloader import build_camvid_dataloaders
from data.utils import visualize_batch, print_batch_class_summary
from data.dataset import load_class_dict
from models.unet import FullUNet
from utils.metrics import (
    compute_pixel_accuracy, 
    compute_per_class_iou, 
    compute_mean_iou,
    compute_iou_per_class_from_loader
)


def compute_metrics_on_loader(model, loader, device, num_classes, class_names):
    """
    Run model on entire loader and compute detailed metrics
    
    Args:
        model: Trained model
        loader: DataLoader for evaluation
        device: Device to run on
        num_classes: Total number of classes
        class_names: List of class names
    
    Returns:
        Dictionary with metrics and predictions
    """
    model.eval()
    all_preds = []
    all_targets = []
    all_ious_per_class = {cls_idx: [] for cls_idx in range(num_classes)}

    with torch.no_grad():
        total_batches = len(loader)
        for batch_idx, (images, masks) in enumerate(loader):
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu()
            masks = masks.cpu()

            if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == total_batches:
                print(f"  [{batch_idx+1}/{total_batches}] batches processed")

            all_preds.append(preds)
            all_targets.append(masks)

            # Per-batch IoU for each class
            batch_ious = compute_per_class_iou(preds, masks, num_classes)
            for cls_idx, iou_val in batch_ious.items():
                all_ious_per_class[cls_idx].append(iou_val)

    # Concatenate all batches
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    # Overall metrics
    pixel_acc = compute_pixel_accuracy(all_preds, all_targets)
    mean_iou = compute_mean_iou(all_preds, all_targets, num_classes)

    # Per-class statistics
    per_class_stats = {}
    for cls_idx in range(num_classes):
        if all_ious_per_class[cls_idx]:
            avg_iou = np.mean(all_ious_per_class[cls_idx])
            std_iou = np.std(all_ious_per_class[cls_idx])
            class_name = class_names[cls_idx] if cls_idx < len(class_names) else f"Class_{cls_idx}"
            per_class_stats[cls_idx] = {
                "name": class_name,
                "avg_iou": avg_iou,
                "std_iou": std_iou,
                "num_samples": len(all_ious_per_class[cls_idx])
            }

    return {
        "pixel_accuracy": pixel_acc,
        "mean_iou": mean_iou,
        "per_class_stats": per_class_stats,
        "all_preds": all_preds,
        "all_targets": all_targets,
    }


def print_metrics_report(metrics, split_name="Test", class_names=None):
    """
    Print detailed metrics report
    
    Args:
        metrics: Dictionary from compute_metrics_on_loader
        split_name: Name of the split (test/val)
        class_names: List of class names for display
    """
    print(f"\n{'='*70}")
    print(f"{split_name.upper()} SET METRICS")
    print(f"{'='*70}")

    print(f"\nOverall Metrics:")
    print(f"  Pixel Accuracy: {metrics['pixel_accuracy']:.4f} ({metrics['pixel_accuracy']*100:.2f}%)")
    print(f"  Mean IoU:       {metrics['mean_iou']:.4f}")

    print(f"\nPer-Class IoU (classes with samples):")
    print(f"{'Index':<10} {'Class Name':<20} {'Avg IoU':<12} {'Std':<10} {'Samples':<10}")
    print("-" * 65)

    for cls_idx in sorted(metrics['per_class_stats'].keys()):
        stats = metrics['per_class_stats'][cls_idx]
        print(f"{cls_idx:<10} {stats['name']:<20} {stats['avg_iou']:.4f}     "
              f"{stats['std_iou']:.4f}   {stats['num_samples']:<10}")

    print(f"{'='*70}\n")


def save_metrics_report(metrics, split_name, output_dir):
    """Save metrics report to text file"""
    report_path = os.path.join(output_dir, f"metrics_report_{split_name}.txt")
    
    with open(report_path, "w") as f:
        f.write(f"{'='*70}\n")
        f.write(f"{split_name.upper()} SET METRICS\n")
        f.write(f"{'='*70}\n\n")

        f.write("Overall Metrics:\n")
        f.write(f"  Pixel Accuracy: {metrics['pixel_accuracy']:.4f} ({metrics['pixel_accuracy']*100:.2f}%)\n")
        f.write(f"  Mean IoU:       {metrics['mean_iou']:.4f}\n\n")

        f.write("Per-Class IoU:\n")
        f.write(f"{'Index':<10} {'Class Name':<20} {'Avg IoU':<12} {'Std':<10} {'Samples':<10}\n")
        f.write("-" * 65 + "\n")

        for cls_idx in sorted(metrics['per_class_stats'].keys()):
            stats = metrics['per_class_stats'][cls_idx]
            f.write(f"{cls_idx:<10} {stats['name']:<20} {stats['avg_iou']:.4f}     "
                    f"{stats['std_iou']:.4f}   {stats['num_samples']:<10}\n")
    
    print(f"Saved metrics report to: {report_path}")


def main():
    """Main testing function"""
    
    # ========== Configuration ==========
    config = get_default_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
    
    os.makedirs(config.output_dir, exist_ok=True)
    
    # ========== Load Data ==========
    print("\n" + "="*70)
    print("Loading Data")
    print("="*70)
    
    loaders, datasets, class_dict_csv = build_camvid_dataloaders(
        search_root=config.search_root,
        image_size=config.image_size,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        use_augmentation=False,  # No augmentation for testing
    )
    
    colors, class_names = load_class_dict(class_dict_csv)
    print(f"Loaded {len(class_names)} classes")
    
    # Determine which split to use (prefer test if available)
    test_loader = loaders.get("test")
    if test_loader is None:
        print("No test set found, using validation set instead")
        test_loader = loaders["val"]
        split_name = "val"
    else:
        split_name = "test"
    
    print(f"Using {split_name} set with {len(test_loader.dataset)} samples")
    
    # ========== Load Model ==========
    print("\n" + "="*70)
    print("Loading Model")
    print("="*70)
    
    model = FullUNet(
        num_classes=config.num_classes,
        pretrained=False
    ).to(device)
    
    if not os.path.exists(config.best_model_path):
        print(f"Error: Model not found at {config.best_model_path}")
        print("   Please run training first to generate the model checkpoint.")
        return
    
    checkpoint = torch.load(config.best_model_path, map_location=device)
    model.load_state_dict(checkpoint)
    print(f"Loaded model from: {config.best_model_path}")
    print(f"   Total params: {model.num_params:,}")
    
    # ========== Compute Metrics ==========
    print("\n" + "="*70)
    print(f"Computing Metrics on {split_name} Set")
    print("="*70)
    
    metrics = compute_metrics_on_loader(
        model, test_loader, device, config.num_classes, class_names
    )
    
    # ========== Print Report ==========
    print_metrics_report(metrics, split_name=split_name, class_names=class_names)
    
    # ========== Save Report ==========
    save_metrics_report(metrics, split_name, config.output_dir)
    
    # ========== Visualize Predictions ==========
    print("\n" + "="*70)
    print("Visualizing Results")
    print("="*70)
    
    # Get a batch for visualization
    val_images, val_masks = next(iter(test_loader))
    val_images_device = val_images.to(device)
    
    with torch.no_grad():
        val_preds = model(val_images_device).argmax(dim=1).cpu()
    
    # Save predictions
    visualize_batch(
        val_images, val_preds, colors, class_names,
        num_samples=4,
        save_path=os.path.join(config.output_dir, f"{split_name}_predictions.png"),
        title_prefix=f"{split_name.upper()} - "
    )
    
    # Save ground truth for comparison
    visualize_batch(
        val_images, val_masks, colors, class_names,
        num_samples=4,
        save_path=os.path.join(config.output_dir, f"{split_name}_ground_truth.png"),
        title_prefix=f"{split_name.upper()} GT - "
    )
    
    # ========== Summary ==========
    print("\n" + "="*70)
    print("Summary")
    print("="*70)
    print(f"Split: {split_name}")
    print(f"Total samples: {len(test_loader.dataset)}")
    print(f"Batch size: {config.batch_size}")
    print(f"Number of classes: {config.num_classes}")
    print(f"Classes present in data: {len(metrics['per_class_stats'])}")
    
    # Best and worst classes
    if metrics['per_class_stats']:
        sorted_classes = sorted(
            metrics['per_class_stats'].items(),
            key=lambda x: x[1]['avg_iou'],
            reverse=True
        )
        
        print(f"\nTop 5 Classes (highest IoU):")
        for cls_idx, stats in sorted_classes[:5]:
            print(f"  {stats['name']:<20} IoU={stats['avg_iou']:.4f}")
        
        print(f"\nBottom 5 Classes (lowest IoU):")
        for cls_idx, stats in sorted_classes[-5:]:
            print(f"  {stats['name']:<20} IoU={stats['avg_iou']:.4f}")
    
    print(f"\nTesting complete! Results saved to: {config.output_dir}")
    print("="*70)


if __name__ == "__main__":
    main()