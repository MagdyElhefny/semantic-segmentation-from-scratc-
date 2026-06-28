"""
models/unet.py
Full UNet Model
"""

import torch
import torch.nn as nn

from .encoder import Encoder
from .decoder import Decoder


class FullUNet(nn.Module):
    """Full UNet with ResNet50 encoder"""
    
    def __init__(
        self,
        num_classes: int = 1,
        pretrained: bool = True,
        freeze_encoder: bool = False,
        encoder_channels: tuple = (64, 256, 512, 1024, 2048),
        decoder_channels: tuple = (256, 128, 64, 32, 16),
    ):
        super().__init__()
        
        self.encoder = Encoder(
            pretrained=pretrained,
            freeze=freeze_encoder
        )
        
        self.decoder = Decoder(
            encoder_channels=encoder_channels,
            decoder_channels=decoder_channels
        )
        
        self.segmentation_head = nn.Conv2d(
            self.decoder.out_channels,
            num_classes,
            kernel_size=1
        )
    
    def forward(self, x):
        features = self.encoder(x)
        decoded = self.decoder(features)
        out = self.segmentation_head(decoded)
        return out
    
    @property
    def num_params(self):
        return sum(p.numel() for p in self.parameters())
    
    @property
    def num_trainable_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)