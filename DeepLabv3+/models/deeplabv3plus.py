"""
Full DeeplabV3+ model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import Encoder
from .aspp import Aspp
from .decoder import Decoder


class DeeplabV3_plus(nn.Module):
    """DeepLabV3+ with Xception backbone."""
    
    def __init__(
        self,
        num_classes: int = 1,
        pretrained: bool = True,
        freeze_encoder: bool = False,
        output_stride: int = 16,
        aspp_out_channels: int = 256,
        decoder_channels: int = 256,
    ):
        super().__init__()
        
        self.encoder = Encoder(
            pretrained=pretrained, freeze=freeze_encoder, output_stride=output_stride
        )
        
        self.aspp = Aspp(
            in_channels=self.encoder.high_level_channels,
            out_channels=aspp_out_channels,
        )
        
        self.decoder = Decoder(
            low_level_channels=self.encoder.low_level_channels,
            aspp_out_channels=aspp_out_channels,
            decoder_channels=decoder_channels,
        )
        
        self.segmentation_head = nn.Conv2d(
            self.decoder.out_channels, num_classes, kernel_size=1
        )
    
    def forward(self, x):
        input_size = x.shape[-2:]
        
        low_level_feat, high_level_feat = self.encoder(x)
        aspp_out = self.aspp(high_level_feat)
        decoded = self.decoder(aspp_out, low_level_feat)
        
        out = self.segmentation_head(decoded)
        out = F.interpolate(out, size=input_size, mode="bilinear", align_corners=False)
        return out