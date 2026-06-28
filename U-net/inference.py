"""
inference.py
Run inference on a single image with the trained UNet model
"""

import os
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from config.config import get_default_config
from data.dataset import load_class_dict
from data.dataloader import get_imagenet_preprocessing
from models.unet import FullUNet


def load_image(image_path, image_size=(256, 256)):
    """Load and preprocess a single image for inference"""
    image = Image.open(image_path).convert("RGB")
    image = image.resize(image_size, Image.BILINEAR)
    image = np.array(image, dtype=np.float32) / 255.0
    
    # Apply ImageNet preprocessing
    preprocess_fn = get_imagenet_preprocessing()
    image = preprocess_fn(image)
    
    # Convert to tensor
    image_tensor = torch.from_numpy(image.transpose(2, 0, 1)).float().unsqueeze(0)
    return image_tensor


def predict_single_image(model, image_tensor, device):
    """Run inference on a single image"""
    model.eval()
    with torch.no_grad():
        image_tensor = image_tensor.to(device)
        output = model(image_tensor)
        pred = output.argmax(dim=1).squeeze(0).cpu().numpy()
    return pred


def visualize_prediction(image_path, prediction, colors, class_names, save_path=None):
    """Visualize original image and prediction side by side"""
    # Load original image for display
    original = Image.open(image_path).convert("RGB")
    original = original.resize((256, 256), Image.BILINEAR)
    original = np.array(original)
    
    # Convert prediction to RGB
    pred_rgb = colors[prediction]
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    axes[0].imshow(original)
    axes[0].set_title("Original Image")
    axes[0].axis("off")
    
    axes[1].imshow(pred_rgb)
    axes[1].set_title("Segmentation Prediction")
    axes[1].axis("off")
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches="tight")
        print(f"Saved prediction to: {save_path}")
    plt.show()
    plt.close()


def main():
    """Main inference function"""
    
    # ========== Configuration ==========
    config = get_default_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # ========== Load Model ==========
    print("\nLoading Model")
    
    # Load class info
    class_dict_path = os.path.join(config.search_root, "**", "class_dict.csv")
    import glob
    class_dict_files = glob.glob(class_dict_path, recursive=True)
    if not class_dict_files:
        print("Could not find class_dict.csv")
        return
    
    colors, class_names = load_class_dict(class_dict_files[0])
    
    # Load model
    model = FullUNet(
        num_classes=config.num_classes,
        pretrained=False
    ).to(device)
    
    if not os.path.exists(config.best_model_path):
        print(f"Model not found at {config.best_model_path}")
        return
    
    checkpoint = torch.load(config.best_model_path, map_location=device)
    model.load_state_dict(checkpoint)
    print(f"Model loaded from: {config.best_model_path}")
    
    # ========== Run Inference ==========
    print("\nRunning Inference")
    
    # Example: Use a sample image from validation set
    # You can replace this with any image path
    from data.dataloader import build_camvid_dataloaders
    loaders, _, _ = build_camvid_dataloaders(
        search_root=config.search_root,
        image_size=config.image_size,
        batch_size=1,
        use_augmentation=False
    )
    
    # Get first validation image
    val_loader = loaders["val"]
    val_images, val_masks = next(iter(val_loader))
    
    # Take first image from batch
    image_tensor = val_images[0:1]
    image_np = image_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    
    # Run inference
    pred = predict_single_image(model, image_tensor, device)
    
    # Visualize
    print("\nVisualizing Prediction")
    
    # Convert tensor to image for display
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_display = (image_np * std + mean).clip(0, 1)
    
    # Show prediction
    pred_rgb = colors[pred]
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(img_display)
    axes[0].set_title("Input Image")
    axes[0].axis("off")
    
    axes[1].imshow(pred_rgb)
    axes[1].set_title("Prediction")
    axes[1].axis("off")
    
    # Show ground truth if available
    gt_mask = val_masks[0].cpu().numpy()
    gt_rgb = colors[gt_mask]
    axes[2].imshow(gt_rgb)
    axes[2].set_title("Ground Truth")
    axes[2].axis("off")
    
    plt.tight_layout()
    plt.savefig(os.path.join(config.output_dir, "single_image_prediction.png"), dpi=100)
    plt.show()
    plt.close()
    
    print(f"Saved prediction to: {config.output_dir}/single_image_prediction.png")
    
    # Print class distribution
    unique, counts = np.unique(pred, return_counts=True)
    print("\nPredicted Class Distribution:")
    for cls, count in zip(unique, counts):
        pct = 100 * count / pred.size
        name = class_names[cls] if cls < len(class_names) else f"Class_{cls}"
        print(f"  {name:<20} {count:>6} pixels ({pct:.2f}%)")


if __name__ == "__main__":
    main()