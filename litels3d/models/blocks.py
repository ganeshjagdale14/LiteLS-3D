"""Building blocks shared by both networks (Section III-E, Fig. 3)."""
import torch.nn as nn


def norm_act(channels):
    """Instance normalization with learnable affine parameters, then LeakyReLU (slope 0.01)."""
    return nn.Sequential(nn.InstanceNorm3d(channels, affine=True, eps=1e-3),
                         nn.LeakyReLU(negative_slope=0.01, inplace=True))


class DSC3D(nn.Module):
    """3D depthwise separable convolution: a k x k x k depthwise convolution (one filter per channel)
    followed by a 1 x 1 x 1 pointwise convolution that mixes the channels. Eqs. (6)-(9)."""

    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        self.depthwise = nn.Conv3d(in_channels, in_channels, kernel_size, padding=kernel_size // 2,
                                   groups=in_channels, bias=False)
        self.pointwise = nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class ConvBlock3D(nn.Module):
    """One depthwise separable convolution unit: DSC3D -> InstanceNorm -> LeakyReLU."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = DSC3D(in_channels, out_channels)
        self.na = norm_act(out_channels)

    def forward(self, x):
        return self.na(self.conv(x))


class DSCBlock(nn.Module):
    """The DSC block of the paper: two depthwise separable convolution units in sequence."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(ConvBlock3D(in_channels, out_channels), ConvBlock3D(out_channels, out_channels))

    def forward(self, x):
        return self.block(x)
