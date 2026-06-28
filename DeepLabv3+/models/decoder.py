"""
Decoder module for DeeplabV3+.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Decoder(nn.Module):
    """Decoder with low-level feature fusion."""
    
    def __init__(self, low_level_channels, aspp_out_channels=256, decoder_channels=256):
        super().__init__()
        
        self.reduce_low_level = nn.Sequential(
            nn.Conv2d(low_level_channels, 48, kernel_size=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )
        
        self.conv_block = nn.Sequential(
            nn.Conv2d(aspp_out_channels + 48, decoder_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(decoder_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(decoder_channels, decoder_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(decoder_channels),
            nn.ReLU(inplace=True),
        )
        
        self.out_channels = decoder_channels
    
    def forward(self, aspp_out, low_level_feat):
        aspp_out = F.interpolate(
            aspp_out, size=low_level_feat.shape[-2:], mode="bilinear", align_corners=False
        )
        low_level_feat = self.reduce_low_level(low_level_feat)
        
        x = torch.cat([aspp_out, low_level_feat], dim=1)
        x = self.conv_block(x)
        return x