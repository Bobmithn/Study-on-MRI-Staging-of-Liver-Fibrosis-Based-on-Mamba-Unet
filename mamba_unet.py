import torch
import torch.nn as nn

class SimpleCNN3D(nn.Module):
    def __init__(self, in_channels=1, num_classes=5):
        super().__init__()
        
        # 编码器
        self.encoder = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d(2),
            
            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d(2),
            
            nn.Conv3d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d(1)
        )
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        # 输入适配层
        if x.dim() == 6:
            x = x.squeeze(1)
        elif x.dim() == 4:
            x = x.unsqueeze(0).unsqueeze(1)
            
        assert x.dim() == 5, f"输入必须是5D, 实际是{x.dim()}D"
        
        # 编码路径
        x = self.encoder(x)
        
        # 分类
        return self.classifier(x)