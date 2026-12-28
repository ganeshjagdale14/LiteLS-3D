"""The baselines trained inside the pipeline, configured as in the paper (Section III-H): SegResNet, DynUNet and
SwinUNETR from MONAI, plus HDC-Net and DMFNet (lightweight_models.py).

They are trained and evaluated inside the LiteLS-3D pipeline: same localizer, same 144^3 window, same loss,
augmentation and schedule. Only the segmentation network changes.
"""
import numpy as np
import torch.nn as nn
import torch.nn.functional as F


class Wrap(nn.Module):
    """Pads the input to a multiple of `mult`, runs the network and crops the output back."""

    def __init__(self, net, mult):
        super().__init__()
        self.net, self.mult = net, mult

    def forward(self, x):
        d, h, w = x.shape[2:]
        pd, ph, pw = (-d) % self.mult, (-h) % self.mult, (-w) % self.mult
        if pd or ph or pw:
            x = F.pad(x, (0, pw, 0, ph, 0, pd))
        out = self.net(x)
        if isinstance(out, (list, tuple)):
            out = out[0]
        return out[:, :, :d, :h, :w]


def build_dynunet(cfg):
    """nnU-Net-style network (MONAI DynUNet), filters 32-320, 16.62M parameters."""
    from monai.networks.nets import DynUNet
    strides = [(1, 1, 1)] + [(2, 2, 2)] * 4
    net = DynUNet(spatial_dims=3, in_channels=len(cfg.data.modalities), out_channels=cfg.data.num_classes,
                  kernel_size=[(3, 3, 3)] * 5, strides=strides, upsample_kernel_size=strides[1:],
                  filters=[32, 64, 128, 256, 320], norm_name=("INSTANCE", {"affine": True}),
                  act_name=("leakyrelu", {"inplace": True, "negative_slope": 0.01}), deep_supervision=False)
    return Wrap(net, 16)


def build_segresnet(cfg):
    """SegResNet, 16 initial filters, blocks (1, 2, 2, 4) / (1, 1, 1), 4.78M parameters."""
    from monai.networks.nets import SegResNet
    net = SegResNet(spatial_dims=3, init_filters=16, in_channels=len(cfg.data.modalities),
                    out_channels=cfg.data.num_classes, blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1), dropout_prob=0.1)
    return Wrap(net, 8)


def build_swinunetr(cfg):
    """Swin UNETR with feature size 24 (15.78M parameters); the input is padded from 144^3 to 160^3."""
    from monai.networks.nets import SwinUNETR
    size = tuple(int(np.ceil(s / 32) * 32) for s in cfg.segmenter.window)
    try:
        net = SwinUNETR(img_size=size, in_channels=len(cfg.data.modalities), out_channels=cfg.data.num_classes,
                        feature_size=24)
    except TypeError:                                   # newer MONAI versions removed img_size
        net = SwinUNETR(in_channels=len(cfg.data.modalities), out_channels=cfg.data.num_classes, feature_size=24)
    return Wrap(net, 32)


# name -> (builder, learning rate)
BASELINES = {"dynunet": (build_dynunet, 5e-4), "segresnet": (build_segresnet, 1e-3), "swinunetr": (build_swinunetr, 2e-4)}

# the two published lightweight networks (HDC-Net, DMFNet), trained in the same way
from baselines.lightweight_models import LIGHTWEIGHT  # noqa: E402

BASELINES.update(LIGHTWEIGHT)
