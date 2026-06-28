"""
Testing script for evaluating the trained model on test/validation set.
"""

import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.config import Config, get_config
from data import (
    build_camvid_dataloaders,
    load_class_dict,
    visualize_predictions
)
from models import DeeplabV3_plus
from utils import compute_metrics_on_loader, print_metrics_report


def main():
    """Main testing function."""
    # Load configuration
    config = get_config()
    device = torch.device(config.DEVICE)
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Create output directory
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    
    # Model path
    model_path = os.path.join(config.OUTPUT_DIR, config.MODEL_SAVE_NAME)
    
    # --- Load data ---
    print("\n--- Loading data ---")
    loaders, datasets, class_dict_csv = build_camvid_dataloaders(
        search_root=config.SEARCH_ROOT,
        image_size=config.IMAGE_SIZE,
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS,
        use_augmentation=False,  # No augmentation for testing
    )
    
    colors, class_names = load_class_dict(class_dict_csv)
    
    # Use test set if available, otherwise use validation set
    test_loader = loaders.get("test")
    if test_loader is None:
        print("Warning: No test set found. Using validation set for evaluation.")
        test_loader = loaders["val"]
        split_name = "val"
    else:
        split_name = "test"
    
    # --- Load model ---
    print(f"\n--- Loading model from {model_path} ---")
    model = DeeplabV3_plus(
        num_classes=config.NUM_CLASSES,
        pretrained=False,
        output_stride=config.OUTPUT_STRIDE
    ).to(device)
    
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        print("Please make sure training completed successfully.")
        return
    
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint)
    print("✓ Model loaded successfully")
    
    # --- Compute metrics ---
    print(f"\n--- Computing metrics on {split_name} set ---")
    metrics = compute_metrics_on_loader(
        model, test_loader, device, config.NUM_CLASSES, class_names
    )
    
    # --- Print report ---
    print_metrics_report(metrics, split_name=split_name)
    
    # --- Save report as text file ---
    report_path = os.path.join(config.OUTPUT_DIR, f"metrics_report_{split_name}.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"{'='*70}\n")
        f.write(f"{split_name.upper()} SET METRICS\n")
        f.write(f"{'='*70}\n\n")
        
        f.write("Overall Metrics:\n")
        f.write(f"  Pixel Accuracy: {metrics['pixel_accuracy']:.4f} ({metrics['pixel_accuracy']*100:.2f}%)\n")
        f.write(f"  Mean IoU:       {metrics['mean_iou']:.4f}\n\n")
        
        f.write("Per-Class IoU:\n")
        f.write(f"{'Class Index':<12} {'Class Name':<20} {'Avg IoU':<12} {'Num Samples':<12}\n")
        f.write("-" * 60 + "\n")
        
        for cls_idx in sorted(metrics['per_class_stats'].keys()):
            stats = metrics['per_class_stats'][cls_idx]
            f.write(f"{cls_idx:<12} {stats['name']:<20} {stats['avg_iou']:.4f}      {stats['num_samples']:<12}\n")
    
    print(f"Report saved to: {report_path}")
    
    # --- Save predictions visualization ---
    print(f"\n--- Generating visualizations ---")
    # Get a batch from validation set for visualization
    val_loader = loaders["val"]
    val_images, val_masks = next(iter(val_loader))
    val_images_device = val_images.to(device)
    
    with torch.no_grad():
        val_preds = model(val_images_device).argmax(dim=1).cpu()
    
    # Visualize predictions
    visualize_predictions(
        val_images,
        val_masks,
        val_preds,
        colors,
        num_samples=4,
        save_path=os.path.join(config.OUTPUT_DIR, "predictions_comparison.png")
    )
    
    # --- Statistics summary ---
    print(f"\n--- Summary of Results ---")
    print(f"Split: {split_name}")
    print(f"Number of samples: {len(test_loader.dataset)}")
    print(f"Batch size: {config.BATCH_SIZE}")
    print(f"Number of classes: {config.NUM_CLASSES}")
    print(f"Classes present in data: {len(metrics['per_class_stats'])}")
    
    print(f"\nTop 5 classes by IoU:")
    top_iou_classes = sorted(
        metrics['per_class_stats'].items(),
        key=lambda x: x[1]['avg_iou'],
        reverse=True
    )[:5]
    for cls_idx, stats in top_iou_classes:
        print(f"  {stats['name']:<20} IoU={stats['avg_iou']:.4f}")
    
    print(f"\nBottom 5 classes by IoU:")
    worst_iou_classes = sorted(
        metrics['per_class_stats'].items(),
        key=lambda x: x[1]['avg_iou']
    )[:5]
    for cls_idx, stats in worst_iou_classes:
        print(f"  {stats['name']:<20} IoU={stats['avg_iou']:.4f}")
    
    print(f"\n✓ Testing complete! All results saved to {config.OUTPUT_DIR}")


if __name__ == "__main__":
    main()