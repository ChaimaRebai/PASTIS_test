import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.residual = nn.Identity()
        if in_channels != out_channels:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        return self.conv(x) + self.residual(x)

class AttentionBlock(nn.Module):
    def __init__(self, in_channels, gate_channels):
        super().__init__()
        self.W_g = nn.Conv2d(gate_channels, in_channels, kernel_size=1)
        self.W_x = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.psi = nn.Conv2d(in_channels, 1, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, g):
        g_conv = self.W_g(g)
        x_conv = self.W_x(x)
        psi = self.relu(g_conv + x_conv)
        psi = self.psi(psi)
        return x * self.sigmoid(psi)

class ImprovedUNet(nn.Module):
    def __init__(self, in_channels=12, out_channels=1, features=[64, 128, 256]):
        super().__init__()
        self.encoder = nn.ModuleList()
        self.pool = nn.MaxPool2d(2, 2)
        prev = in_channels
        for f in features:
            self.encoder.append(DoubleConv(prev, f))
            prev = f
        self.bottleneck = DoubleConv(features[-1], features[-1]*2)
        # decoder
        self.upconvs = nn.ModuleList()
        self.attentions = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for f in reversed(features):
            self.upconvs.append(nn.ConvTranspose2d(f*2, f, kernel_size=2, stride=2))
            self.attentions.append(AttentionBlock(f, f))
            self.decoders.append(DoubleConv(f*2, f))
        self.final = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        # expect x: [B, C, H, W]
        skips = []
        for enc in self.encoder:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        skips = skips[::-1]
        for i in range(len(self.upconvs)):
            x = self.upconvs[i](x)
            skip = skips[i]
            att = self.attentions[i](skip, x)
            x = torch.cat([att, x], dim=1)
            x = self.decoders[i](x)
        return self.final(x)
