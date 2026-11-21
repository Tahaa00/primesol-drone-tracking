"""Training-only tiny CNN, static Hailo export: NCHW float32 in 0..255."""
import torch
from torch import nn


class DroneCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 3
        for width in (16, 32, 64):
            for _ in range(2):
                layers.extend([nn.Conv2d(channels, width, 3, padding=1, bias=False),
                               nn.BatchNorm2d(width), nn.ReLU()])
                channels = width
            layers.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(64, 1)

    def forward(self, x):
        return self.head(torch.flatten(self.pool(self.features(x / 255.0)), 1))
