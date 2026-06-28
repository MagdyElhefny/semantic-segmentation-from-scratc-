"""
models/encoder.py
ResNet Encoder
"""

import torch
import torch.nn as nn
import torchvision.models as models


class Encoder(nn.Module):
    """ResNet50 Encoder for UNet"""
    
    def __init__(self, pretrained: bool = True, freeze: bool = False):
        super().__init__()
        
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        resnet = models.resnet50(weights=weights)
        
        self.stem = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu
        )
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        
        if freeze:
            for param in self.parameters():
                param.requires_grad = False
    
    def forward(self, x):
        x0 = self.stem(x)              # (B, 64, H/2, W/2)
        x0_pool = self.maxpool(x0)     # (B, 64, H/4, W/4)
        x1 = self.layer1(x0_pool)      # (B, 256, H/4, W/4)
        x2 = self.layer2(x1)           # (B, 512, H/8, W/8)
        x3 = self.layer3(x2)           # (B, 1024, H/16, W/16)
        x4 = self.layer4(x3)           # (B, 2048, H/32, W/32)
        
        return [x0, x1, x2, x3, x4]