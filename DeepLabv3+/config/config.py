"""
Configuration settings for the semantic segmentation project.
"""

import os
from dataclasses import dataclass
from typing import Tuple, Optional


@dataclass
class Config:
    """Configuration class for all project settings."""
    
    # Data settings
    SEARCH_ROOT: str = "/kaggle/input"
    IMAGE_SIZE: Tuple[int, int] = (512, 512)
    BATCH_SIZE: int = 8
    NUM_WORKERS: int = 2
    NUM_CLASSES: int = 32
    
    # Training settings
    NUM_EPOCHS: int = 200
    LEARNING_RATE: float = 0.0001
    FREEZE_ENCODER_EPOCHS: int = 0  # 0 = train encoder from start
    EARLY_STOPPING_PATIENCE: int = 10
    
    # Model settings
    PRETRAINED: bool = True
    OUTPUT_STRIDE: int = 16
    ASPP_OUT_CHANNELS: int = 256
    DECODER_CHANNELS: int = 256
    
    # Loss settings
    CE_WEIGHT: float = 1.0
    DICE_WEIGHT: float = 1.0
    USE_WEIGHTS_IN_DICE: bool = True
    
    # Output settings
    OUTPUT_DIR: str = "/kaggle/working"
    MODEL_SAVE_NAME: str = "best_deeplabv3plus_camvid.pth"
    
    # Device
    DEVICE: Optional[str] = None
    
    def __post_init__(self):
        """Setup device and create output directory."""
        import torch
        if self.DEVICE is None:
            self.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        
        os.makedirs(self.OUTPUT_DIR, exist_ok=True)


# Default configuration
config = Config()


def get_config() -> Config:
    """Get the configuration instance."""
    return config