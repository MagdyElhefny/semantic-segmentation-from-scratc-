"""
config/config.py
All project configuration settings in one place
"""

import os
from dataclasses import dataclass
from typing import Tuple, Optional


@dataclass
class Config:
    """Main project configuration"""
    
    # ========== Data Paths ==========
    search_root: str = "/kaggle/input"
    output_dir: str = "/kaggle/working"
    
    # ========== Image Settings ==========
    image_size: Tuple[int, int] = (256, 256)
    num_classes: int = 32
    
    # ========== Training Settings ==========
    batch_size: int = 8
    num_workers: int = 2
    num_epochs: int = 200
    learning_rate: float = 3e-4
    freeze_encoder_epochs: int = 0  # 0 = train encoder from start
    
    # ========== Early Stopping ==========
    early_stopping_patience: int = 7
    early_stopping_min_delta: float = 0.0
    
    # ========== Class Weights ==========
    use_class_weights: bool = True
    class_weight_max_batches: Optional[int] = None  # None = use all data
    
    # ========== Model Settings ==========
    pretrained_encoder: bool = True
    
    # ========== Augmentation ==========
    use_augmentation: bool = True
    
    # ========== Model Checkpoints ==========
    @property
    def best_model_path(self) -> str:
        return os.path.join(self.output_dir, "best_unet_camvid.pth")
    
    @property
    def last_model_path(self) -> str:
        return os.path.join(self.output_dir, "last_unet_camvid.pth")
    
    @property
    def training_curves_path(self) -> str:
        return os.path.join(self.output_dir, "training_curves.png")


def get_default_config() -> Config:
    """Create default configuration"""
    return Config()