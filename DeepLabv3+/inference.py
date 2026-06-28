"""
Inference script for running the trained model on single images.
"""

import os
import sys
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt
import argparse

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.config import get_config
from data import load_class_dict, rgb_mask_to_class_mask
from models import DeeplabV3_plus


def preprocess_image(image_path, image_size=(512, 512)):
    """
    Preprocess a single image for inference.
    """
    # Load and resize image
    image = Image.open(image_path).convert("RGB")
    image = image.resize(image_size, Image.BILINEAR)
    image = np.array(image, dtype=np.float32) / 255.0
    
    # Normalize with ImageNet stats
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image = (image - mean) / std
    
    # Convert to tensor
    image_tensor = torch.from_numpy(image.transpose(2, 0, 1)).float()
    image_tensor = image_tensor.unsqueeze(0)  # Add batch dimension
    
    return image_tensor


def denormalize_image(image_tensor):
    """Denormalize image for visualization."""
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    
    img = image_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    img = (img * std + mean).clip(0, 1)
    return img


def overlay_mask(image, mask, colors, alpha=0.5):
    """Overlay mask on image with transparency."""
    # Convert mask to RGB
    mask_rgb = colors[mask]
    
    # Blend image and mask
    overlay = image * (1 - alpha) + mask_rgb * alpha
    return overlay.clip(0, 1)


def visualize_inference(image, mask, colors, save_path=None):
    """Visualize inference results."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    axes[0].imshow(image)
    axes[0].set_title("Original Image")
    axes[0].axis("off")
    
    # Mask
    mask_rgb = colors[mask]
    axes[1].imshow(mask_rgb)
    axes[1].set_title("Segmentation Mask")
    axes[1].axis("off")
    
    # Overlay
    overlay = overlay_mask(image, mask, colors)
    axes[2].imshow(overlay)
    axes[2].set_title("Overlay")
    axes[2].axis("off")
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches="tight")
        print(f"Saved inference result to: {save_path}")
    
    plt.show()
    plt.close()


def main():
    """Main inference function."""
    parser = argparse.ArgumentParser(description="Run inference on a single image")
    parser.add_argument("--image_path", type=str, required=True,
                        help="Path to input image")
    parser.add_argument("--model_path", type=str, default=None,
                        help="Path to model checkpoint (default: best model)")
    parser.add_argument("--output_path", type=str, default=None,
                        help="Path to save visualization (optional)")
    parser.add_argument("--image_size", type=int, nargs=2, default=[512, 512],
                        help="Image size for inference")
    
    args = parser.parse_args()
    
    # Load configuration
    config = get_config()
    device = torch.device(config.DEVICE)
    print(f"Using device: {device}")
    
    # Set model path
    if args.model_path is None:
        model_path = os.path.join(config.OUTPUT_DIR, config.MODEL_SAVE_NAME)
    else:
        model_path = args.model_path
    
    # Set output path
    if args.output_path is None:
        output_path = os.path.join(config.OUTPUT_DIR, "inference_result.png")
    else:
        output_path = args.output_path
    
    # Load class dictionary
    from data import find_camvid_root, find_class_dict_csv
    camvid_root = find_camvid_root(config.SEARCH_ROOT)
    class_dict_csv = find_class_dict_csv(camvid_root)
    colors, class_names = load_class_dict(class_dict_csv)
    
    # Load model
    print(f"Loading model from: {model_path}")
    model = DeeplabV3_plus(
        num_classes=config.NUM_CLASSES,
        pretrained=False,
        output_stride=config.OUTPUT_STRIDE
    ).to(device)
    
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return
    
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint)
    model.eval()
    print("✓ Model loaded successfully")
    
    # Preprocess image
    image_size = tuple(args.image_size)
    print(f"Processing image: {args.image_path}")
    image_tensor = preprocess_image(args.image_path, image_size)
    image_tensor = image_tensor.to(device)
    
    # Run inference
    with torch.no_grad():
        output = model(image_tensor)
        pred_mask = output.argmax(dim=1).squeeze(0).cpu().numpy()
    
    # Denormalize image for visualization
    image_np = denormalize_image(image_tensor)
    
    # Visualize results
    visualize_inference(image_np, pred_mask, colors, save_path=output_path)
    
    # Print class distribution
    unique, counts = np.unique(pred_mask, return_counts=True)
    print("\nClass distribution in segmentation:")
    for cls_idx, count in zip(unique, counts):
        class_name = class_names[cls_idx] if cls_idx < len(class_names) else "Unknown"
        percentage = 100 * count / pred_mask.size
        print(f"  {class_name}: {percentage:.2f}%")


if __name__ == "__main__":
    main()