"""
Training script for DeeplabV3+ on CamVid dataset.
"""

import os
import sys
import time
import torch

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.config import get_config
from data import (
    build_camvid_dataloaders,
    load_class_dict,
    visualize_batch,
    print_batch_class_summary
)
from models import DeeplabV3_plus
from utils import (
    compute_class_weights,
    CombinedLoss,
    train_one_epoch,
    validate,
    plot_training_curves,
    EarlyStopping
)


def main():
    """Main training function."""
    # Load configuration
    config = get_config()
    device = torch.device(config.DEVICE)
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Create output directory
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    
    # --- Load data ---
    print("\n--- Loading data ---")
    loaders, datasets, class_dict_csv = build_camvid_dataloaders(
        search_root=config.SEARCH_ROOT,
        image_size=config.IMAGE_SIZE,
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS,
        use_augmentation=True,
    )
    
    train_loader = loaders["train"]
    val_loader = loaders["val"]
    
    colors, class_names = load_class_dict(class_dict_csv)
    
    # --- Quick preview before training ---
    print("\n--- Previewing one batch before training ---")
    sample_images, sample_masks = next(iter(train_loader))
    print_batch_class_summary(sample_masks, class_names)
    visualize_batch(
        sample_images, sample_masks, colors, class_names,
        num_samples=3,
        save_path=os.path.join(config.OUTPUT_DIR, "sample_batch_before_training.png")
    )
    
    # --- Build the model ---
    print("\n--- Building the model ---")
    model = DeeplabV3_plus(
        num_classes=config.NUM_CLASSES,
        pretrained=config.PRETRAINED,
        freeze_encoder=False,
        output_stride=config.OUTPUT_STRIDE,
        aspp_out_channels=config.ASPP_OUT_CHANNELS,
        decoder_channels=config.DECODER_CHANNELS
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params:,} | Trainable: {trainable_params:,}")
    
    # --- Compute class weights ---
    print("\n--- Computing class weights (to handle class imbalance) ---")
    class_weights = compute_class_weights(train_loader, config.NUM_CLASSES, device)
    for name, w in zip(class_names, class_weights.tolist()):
        print(f"  {name:<20} weight={w:.3f}")
    
    # --- Loss function ---
    loss_fn = CombinedLoss(
        num_classes=config.NUM_CLASSES,
        class_weights=class_weights,
        ce_weight=config.CE_WEIGHT,
        dice_weight=config.DICE_WEIGHT,
        use_weights_in_dice=config.USE_WEIGHTS_IN_DICE
    )
    
    # --- Optimizer and scheduler ---
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=0.01
    )
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )
    
    # --- Freeze encoder if configured ---
    if config.FREEZE_ENCODER_EPOCHS > 0:
        print(f"\nFreezing the encoder for the first {config.FREEZE_ENCODER_EPOCHS} epochs...")
        for param in model.encoder.parameters():
            param.requires_grad = False
    
    # --- Training loop ---
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_miou": []
    }
    best_val_loss = float("inf")
    early_stopping = EarlyStopping(patience=config.EARLY_STOPPING_PATIENCE)
    
    print("\n--- Starting training ---")
    for epoch in range(config.NUM_EPOCHS):
        epoch_start = time.time()
        
        # Unfreeze encoder after configured epochs
        if config.FREEZE_ENCODER_EPOCHS > 0 and epoch == config.FREEZE_ENCODER_EPOCHS:
            print("Unfreezing the encoder now...")
            for param in model.encoder.parameters():
                param.requires_grad = True
            # Re-initialize optimizer with all parameters
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=config.LEARNING_RATE,
                weight_decay=0.01
            )
        
        # Train and validate
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, loss_fn, device,
            epoch, config.NUM_EPOCHS
        )
        
        val_loss, val_acc, val_miou = validate(
            model, val_loader, loss_fn, device,
            config.NUM_CLASSES, epoch, config.NUM_EPOCHS
        )
        
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]
        epoch_time = time.time() - epoch_start
        
        # Print epoch results
        print(f"Epoch {epoch+1}/{config.NUM_EPOCHS} | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_mIoU={val_miou:.4f} | "
              f"lr={current_lr:.2e} | time={epoch_time:.1f}s")
        
        # Store history
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_miou"].append(val_miou)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model_path = os.path.join(config.OUTPUT_DIR, config.MODEL_SAVE_NAME)
            torch.save(model.state_dict(), model_path)
            print(f"  -> Saved best model (val_loss={val_loss:.4f})")
        
        # Early stopping check
        if early_stopping.step(val_loss):
            print(f"\nEarly stopping: no improvement for {config.EARLY_STOPPING_PATIENCE} epochs.")
            print(f"Best val_loss: {early_stopping.best_loss:.4f}")
            break
    
    # --- Save last checkpoint ---
    last_model_path = os.path.join(config.OUTPUT_DIR, "last_deeplabv3plus_camvid.pth")
    torch.save(model.state_dict(), last_model_path)
    
    # --- Plot training curves ---
    plot_training_curves(
        history,
        os.path.join(config.OUTPUT_DIR, "training_curves.png")
    )
    
    # --- Preview results after training ---
    print("\n--- Previewing results after training ---")
    model.eval()
    val_images, val_masks = next(iter(val_loader))
    val_images_device = val_images.to(device)
    
    with torch.no_grad():
        val_preds = model(val_images_device).argmax(dim=1).cpu()
    
    visualize_batch(
        val_images,
        val_preds,
        colors,
        class_names,
        num_samples=3,
        save_path=os.path.join(config.OUTPUT_DIR, "predictions_after_training.png")
    )
    
    print("\nTraining complete! Files saved:")
    print(f"  - {config.MODEL_SAVE_NAME}")
    print(f"  - last_deeplabv3plus_camvid.pth")
    print(f"  - training_curves.png")
    print(f"  - predictions_after_training.png")
    print(f"  - sample_batch_before_training.png")


if __name__ == "__main__":
    main()