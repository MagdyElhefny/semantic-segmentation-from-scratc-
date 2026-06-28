"""
Xception encoder for DeeplabV3+.
"""

import torch
import torch.nn as nn
import timm


class Encoder(nn.Module):
    """Xception encoder with pretrained weights."""
    
    def __init__(self, pretrained=True, freeze=False, output_stride=16):
        super().__init__()
        
        self.backbone = timm.create_model(
            "xception41",
            pretrained=pretrained,
            features_only=True,
            output_stride=output_stride,
            out_indices=(1, 4),
        )
        
        channels = self.backbone.feature_info.channels()
        self.low_level_channels = channels[0]
        self.high_level_channels = channels[1]
        
        if freeze:
            for param in self.backbone.parameters():
                param.requires_grad = False
    
    def forward(self, x):
        low_level_feat, high_level_feat = self.backbone(x)
        return low_level_feat, high_level_feat