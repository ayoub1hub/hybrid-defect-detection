"""A compact U-Net for mutually exclusive pixel labels."""
import torch
from torch import nn
from torch.nn import functional as F


class DoubleConv(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )


class UpBlock(nn.Module):
    def __init__(self, in_channels, skip_channels):
        super().__init__()
        self.project = nn.Conv2d(in_channels, skip_channels, 1)
        self.conv = DoubleConv(2 * skip_channels, skip_channels)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat((self.project(x), skip), dim=1))


class UNet(nn.Module):
    def __init__(self, num_classes, base=16):
        super().__init__()
        channels = [base * 2**i for i in range(5)]
        self.encoders = nn.ModuleList(
            DoubleConv(3 if i == 0 else channels[i-1], c) for i, c in enumerate(channels)
        )
        self.pool = nn.MaxPool2d(2)
        self.decoders = nn.ModuleList(
            UpBlock(channels[i], channels[i-1]) for i in range(4, 0, -1)
        )
        self.output = nn.Conv2d(base, num_classes, 1)

    def forward(self, x):
        skips = []
        for i, encoder in enumerate(self.encoders):
            if i:
                x = self.pool(x)
            x = encoder(x)
            skips.append(x)
        for decoder, skip in zip(self.decoders, reversed(skips[:-1])):
            x = decoder(x, skip)
        return self.output(x)
