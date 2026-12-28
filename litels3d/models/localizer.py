"""Stage 1: the tumor localization network (Section III-C, Fig. 2a). 77,213 parameters."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvBlock3D


class MaskLocalizerNet(nn.Module):
    """A small 3D U-Net: (B, 4, 64, 64, 64) -> (B, 1, 64, 64, 64) whole-tumor logits."""

    def __init__(self, in_channels=4, base_filters=16, depth=3):
        super().__init__()

        def double(cin, cout):
            return nn.Sequential(ConvBlock3D(cin, cout), ConvBlock3D(cout, cout))

        widths = [base_filters * 2 ** i for i in range(depth + 1)]          # 16, 32, 64, 128
        self.encoders = nn.ModuleList()
        cin = in_channels
        for w in widths[:-1]:
            self.encoders.append(double(cin, w))
            cin = w
        self.pool = nn.MaxPool3d(2)
        self.bottleneck = double(widths[-2], widths[-1])
        self.decoders = nn.ModuleList(double(widths[i + 1] + widths[i], widths[i]) for i in range(depth - 1, -1, -1))
        self.head = nn.Conv3d(widths[0], 1, kernel_size=1)

    def forward(self, x):
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for dec, skip in zip(self.decoders, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
            x = dec(torch.cat([x, skip], dim=1))
        return self.head(x)
