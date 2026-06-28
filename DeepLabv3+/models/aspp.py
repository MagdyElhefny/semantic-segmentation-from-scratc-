"""
ASPP (Atrous Spatial Pyramid Pooling) module for DeeplabV3+.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AsppConv(nn.Module):
    """Atrous convolution block for ASPP."""
    
    def __init__(self, in_channels, out_channels, dilation):
        super().__init__()
        
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            dilation=dilation,
            padding=dilation,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class AsppPool(nn.Module):
    """Pooling branch for ASPP."""
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        size = x.shape[-2:]
        x = self.pool(x)
        x = self.conv(x)
        return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


class Aspp(nn.Module):
    """ASPP module with multiple atrous convolutions."""
    
    def __init__(self, in_channels, out_channels=256, atrous_rates=(6, 12, 18)):
        super().__init__()
        r1, r2, r3 = atrous_rates
        
        self.b1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        
        self.b2 = AsppConv(in_channels, out_channels, r1)
        self.b3 = AsppConv(in_channels, out_channels, r2)
        self.b4 = AsppConv(in_channels, out_channels, r3)
        self.b5 = AsppPool(in_channels, out_channels)
        
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * 5, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )
    
    def forward(self, x):
        branches = [
            self.b1(x),
            self.b2(x),
            self.b3(x),
            self.b4(x),
            self.b5(x),
        ]
        x = torch.cat(branches, dim=1)
        return self.project(x)