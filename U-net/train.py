"""
train.py
Main training script for CamVid Semantic Segmentation
"""

import os
import time
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from config.config import get_default_config
from data.dataloader import build_camvid_dataloaders
from data.utils import visualize_batch, print_batch_class_summary
from data.dataset import load_class_dict
from models.unet import FullUNet
from utils.training import train_one_epoch, validate, compute_class_weights
from utils.early_stopping import EarlyStopping


def plot_training_curves(history, save_path):
    """Plot training curves"""
    epochs = range(1, len(history["train_loss"]) + 1)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    axes[0].plot(epochs, history["train_loss"], label="Train", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], label="Val", linewidth=2)
    axes[0].set_title("Loss", fontsize=14)
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(epochs, history["train_acc"], label="Train", linewidth=2)
    axes[1].plot(epochs, history["val_acc"], label="Val", linewidth=2)
    axes[1].set_title("Pixel Accuracy", fontsize=14)
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    axes[2].plot(epochs, history["val_miou"], label="Val mIoU", color="green", linewidth=2)
    axes[2].set_title("Mean IoU (Validation)", fontsize=14)
    axes[2].set_xlabel("Epoch")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    print(f"Saved training curves to: {save_path}")
    plt.close()


def main():
    """Main training function"""
    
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
        use_augmentation=config.use_augmentation,
    )
    
    train_loader = loaders["train"]
    val_loader = loaders["val"]
    
    colors, class_names = load_class_dict(class_dict_csv)
    print(f"Total classes: {len(class_names)}")
    
    # ========== Data Preview ==========
    print("\n📸 Previewing one batch")
    sample_images, sample_masks = next(iter(train_loader))
    print_batch_class_summary(sample_masks, class_names)
    visualize_batch(
        sample_images, sample_masks, colors, class_names,
        num_samples=3,
        save_path=f"{config.output_dir}/sample_batch_before_training.png",
        title_prefix="Before Training - "
    )
    
    # ========== Build Model ==========
    print("\n" + "="*70)
    print("Building Model")
    print("="*70)
    
    model = FullUNet(
        num_classes=config.num_classes,
        pretrained=config.pretrained_encoder,
        freeze_encoder=False
    ).to(device)
    
    print(f"Total params: {model.num_params:,}")
    print(f"Trainable params: {model.num_trainable_params:,}")
    
    # ========== Class Weights ==========
    print("\nComputing class weights")
    
    if config.use_class_weights:
        class_weights = compute_class_weights(
            train_loader, config.num_classes, device,
            max_batches=config.class_weight_max_batches
        )
        print(f"Class weights (normalized):")
        for name, w in zip(class_names, class_weights.tolist()):
            if w > 0:
                print(f"  {name:<20} weight={w:.3f}")
        loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    else:
        loss_fn = nn.CrossEntropyLoss()
    
    # ========== Optimizer & Scheduler ==========
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, verbose=True
    )
    
    # ========== Freeze Encoder Temporarily ==========
    if config.freeze_encoder_epochs > 0:
        print(f"\nFreezing encoder for first {config.freeze_encoder_epochs} epochs")
        for param in model.encoder.parameters():
            param.requires_grad = False
    
    # ========== Early Stopping ==========
    early_stopping = EarlyStopping(
        patience=config.early_stopping_patience,
        min_delta=config.early_stopping_min_delta
    )
    
    # ========== Training Loop ==========
    print("\n" + "="*70)
    print("Starting Training")
    print("="*70)
    
    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": [], "val_miou": []
    }
    best_val_loss = float("inf")
    best_epoch = 0
    
    for epoch in range(config.num_epochs):
        epoch_start = time.time()
        
        # Unfreeze