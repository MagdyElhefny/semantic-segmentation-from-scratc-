"""
models/decoder.py
UNet Decoder with skip connections
"""

import torch
import torch.nn as nn


class DecoderBlock(nn.Module):
    """Decoder block with skip connection"""
    
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        
        self.upsample = nn.ConvTranspose2d(
            in_channels, in_channels, kernel_size=2, stride=2
        )
        
        conv_in_channels = in_channels + skip_channels
        
        self.conv_block = nn.Sequential(
            nn.Conv2d(conv_in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x, skip):
        x = self.upsample(x)
        x = torch.cat([x, skip], dim=1)
        x = self.conv_block(x)
        return x


class Decoder(nn.Module):
    """UNet Decoder"""
    
    def __init__(
        self,
        encoder_channels: tuple = (64, 256, 512, 1024, 2048),
        decoder_channels: tuple = (256, 128, 64, 32, 16)
    ):
        super().__init__()
        
        c0, c1, c2, c3, c4 = encoder_channels
        d0, d1, d2, d3, d4 = decoder_channels
        
        self.block1 = DecoderBlock(in_channels=c4, skip_channels=c3, out_channels=d0)
        self.block2 = DecoderBlock(in_channels=d0, skip_channels=c2, out_channels=d1)
        self.block3 = DecoderBlock(in_channels=d1, skip_channels=c1, out_channels=d2)
        self.block4 = DecoderBlock(in_channels=d2, skip_channels=c0, out_channels=d3)
        
        self.upsample = nn.ConvTranspose2d(d3, d4, kernel_size=2, stride=2)
        self.conv_block = nn.Sequential(
            nn.Conv2d(d4, d4, kernel_size=3, padding=1),
            nn.BatchNorm2d(d4),
            nn.ReLU(inplace=True)
        )
        
        self.out_channels = d4
    
    def forward(self, features):
        x0, x1, x2, x3, x4 = features
        
        x = self.block1(x4, x3)
        x = self.block2(x, x2)
        x = self.block3(x, x1)
        x = self.block4(x, x0)
        
        x = self.upsample(x)
        x = self.conv_block(x)
        
        return x