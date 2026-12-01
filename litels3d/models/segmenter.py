"""Stage 2: the depthwise separable 3D U-Net that segments the window (Section III-E, Fig. 2b). 1.05M parameters."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvBlock3D, DSCBlock


class SegmentationNet(nn.Module):
    """(B, 4, 144, 144, 144) -> (B, 4, 144, 144, 144) logits for background, NCR, ED and ET.

    Encoder widths 32, 64, 128, 256 (144^3 ... 18^3), bottleneck 320 at 9^3. Levels are joined by max pooling
    and a 1x1x1 convolution that changes the channel count (Eq. 10); the decoder up-samples trilinearly,
    reduces the channels, concatenates the skip connection and fuses it with a 1x1x1 convolution (Eq. 11).
    """

    def __init__(self, in_channels=4, num_classes=4, base_filters=32, depth=4, bottleneck_cap=320, dropout_p=0.1):
        super().__init__()
        enc = [base_filters * 2 ** i for i in range(depth)]
        bott = min(enc[-1] * 2, bottleneck_cap)
        self.depth = depth

        self.stem = ConvBlock3D(in_channels, enc[0])
        self.encoder_blocks = nn.ModuleList([DSCBlock(enc[0], enc[0])])
        self.encoder_projections = nn.ModuleList()
        self.pools = nn.ModuleList()
        for level in range(1, depth):
            self.pools.append(nn.MaxPool3d(2))
            self.encoder_projections.append(nn.Conv3d(enc[level - 1], enc[level], kernel_size=1, bias=False))
            self.encoder_blocks.append(DSCBlock(enc[level], enc[level]))

        self.bottleneck_pool = nn.MaxPool3d(2)
        self.bottleneck_projection = nn.Conv3d(enc[-1], bott, kernel_size=1, bias=False)
        self.bottleneck_block = DSCBlock(bott, bott)
        self.dropout = nn.Dropout3d(dropout_p) if dropout_p > 0 else nn.Identity()

        self.decoder_reduce, self.decoder_fuse, self.decoder_blocks = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        prev = bott
        for ch in reversed(enc):
            self.decoder_reduce.append(nn.Conv3d(prev, ch, kernel_size=1, bias=False))
            self.decoder_fuse.append(nn.Conv3d(2 * ch, ch, kernel_size=1, bias=False))
            self.decoder_blocks.append(DSCBlock(ch, ch))
            prev = ch
        self.output_head = nn.Conv3d(enc[0], num_classes, kernel_size=1)

    def forward(self, x):
        x = self.encoder_blocks[0](self.stem(x))
        skips = [x]
        for level in range(1, self.depth):
            x = self.encoder_blocks[level](self.encoder_projections[level - 1](self.pools[level - 1](x)))
            skips.append(x)
        x = self.dropout(self.bottleneck_block(self.bottleneck_projection(self.bottleneck_pool(x))))
        for i in range(self.depth):
            skip = skips[self.depth - 1 - i]
            x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
            x = self.decoder_reduce[i](x)
            x = self.decoder_fuse[i](torch.cat([x, skip], dim=1))
            x = self.decoder_blocks[i](x)
        return self.output_head(x)
