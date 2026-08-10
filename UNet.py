from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.1):
        super(ConvBlock1D, self).__init__()

        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=21, padding=10),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv1d(out_channels, out_channels, kernel_size=21, padding=10),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),

            nn.Dropout(dropout)
        )



    def forward(self, x):
        return self.conv(x)


class UNet1D(nn.Module):
    def __init__(self):
        super(UNet1D, self).__init__()

        self.enc1 = ConvBlock1D(1, 32, dropout=0.05)
        self.enc2 = ConvBlock1D(32, 64, dropout=0.10)
        #self.enc3 = ConvBlock1D(64, 128, dropout=0.15)
        #self.enc4 = ConvBlock1D(128, 256, dropout=0.20)

        self.pool = nn.MaxPool1d(2)

        #self.bottleneck = ConvBlock1D(256, 512, dropout=0.30)
        self.bottleneck = ConvBlock1D(64, 128, dropout=0.30)

        #self.dec4 = ConvBlock1D(512 + 256, 256, dropout=0.20)
        #self.dec3 = ConvBlock1D(256 + 128, 128, dropout=0.15)
        self.dec2 = ConvBlock1D(128 + 64, 64, dropout=0.10)
        self.dec1 = ConvBlock1D(64 + 32, 32, dropout=0.05)

        self.out = nn.Conv1d(32, 1, kernel_size=1)
        # self.enc1 = ConvBlock1D(1, 32, dropout=0.05)
        # self.enc2 = ConvBlock1D(32, 64, dropout=0.10)
        # self.enc3 = ConvBlock1D(64, 128, dropout=0.15)
        # self.enc4 = ConvBlock1D(128, 256, dropout=0.20)

        # self.pool = nn.MaxPool1d(2)

        # self.bottleneck = ConvBlock1D(256, 512, dropout=0.30)

        # self.dec4 = ConvBlock1D(512 + 256, 256, dropout=0.20)
        # self.dec3 = ConvBlock1D(256 + 128, 128, dropout=0.15)
        # self.dec2 = ConvBlock1D(128 + 64, 64, dropout=0.10)
        # self.dec1 = ConvBlock1D(64 + 32, 32, dropout=0.05)

        # self.out = nn.Conv1d(32, 1, kernel_size=1)

    def forward(self, x):
        
        e1 = self.enc1(x)
        p1 = self.pool(e1)

        e2 = self.enc2(p1)
        p2 = self.pool(e2)

        # e3 = self.enc3(p2)
        # p3 = self.pool(e3)

        # e4 = self.enc4(p3)
        # p4 = self.pool(e4)

        #b = self.bottleneck(p4)
        b = self.bottleneck(p2)

        # u4 = F.interpolate(b, size=e4.shape[-1], mode="linear", align_corners=False)
        # u4 = torch.cat([u4, e4], dim=1)
        # d4 = self.dec4(u4)

        # u3 = F.interpolate(d4, size=e3.shape[-1], mode="linear", align_corners=False)
        # u3 = torch.cat([u3, e3], dim=1)
        # d3 = self.dec3(u3)

        #u2 = F.interpolate(d3, size=e2.shape[-1], mode="linear", align_corners=False)
        u2 = F.interpolate(b, size=e2.shape[-1], mode="linear", align_corners=False)
        u2 = torch.cat([u2, e2], dim=1)
        d2 = self.dec2(u2)

        u1 = F.interpolate(d2, size=e1.shape[-1], mode="linear", align_corners=False)
        u1 = torch.cat([u1, e1], dim=1)
        d1 = self.dec1(u1)
        # e1 = self.enc1(x)
        # p1 = self.pool(e1)

        # e2 = self.enc2(p1)
        # p2 = self.pool(e2)

        # e3 = self.enc3(p2)
        # p3 = self.pool(e3)

        # e4 = self.enc4(p3)
        # p4 = self.pool(e4)

        # b = self.bottleneck(p4)

        # u4 = F.interpolate(b, size=e4.shape[-1], mode="linear", align_corners=False)
        # u4 = torch.cat([u4, e4], dim=1)
        # d4 = self.dec4(u4)

        # u3 = F.interpolate(d4, size=e3.shape[-1], mode="linear", align_corners=False)
        # u3 = torch.cat([u3, e3], dim=1)
        # d3 = self.dec3(u3)

        # u2 = F.interpolate(d3, size=e2.shape[-1], mode="linear", align_corners=False)
        # u2 = torch.cat([u2, e2], dim=1)
        # d2 = self.dec2(u2)

        # u1 = F.interpolate(d2, size=e1.shape[-1], mode="linear", align_corners=False)
        # u1 = torch.cat([u1, e1], dim=1)
        # d1 = self.dec1(u1)

        #[B, 32, L] → [B, 1, L]
        logits = self.out(d1)
        return logits