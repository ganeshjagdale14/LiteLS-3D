from .blocks import DSC3D, ConvBlock3D, DSCBlock
from .localizer import MaskLocalizerNet
from .segmenter import SegmentationNet

# segmenter architectures that live in this package (the MONAI baselines are in baselines/monai_models.py)
SEGMENTER_ARCHS = ["litels3d"]


def build_localizer(cfg):
    return MaskLocalizerNet(in_channels=len(cfg.data.modalities), base_filters=cfg.localizer.base_filters,
                            depth=cfg.localizer.depth)


def build_segmenter(cfg, arch="litels3d"):
    """The segmentation network of the paper."""
    if arch == "litels3d":
        return SegmentationNet(in_channels=len(cfg.data.modalities), num_classes=cfg.data.num_classes,
                               base_filters=cfg.segmenter.base_filters, depth=cfg.segmenter.depth,
                               bottleneck_cap=cfg.segmenter.bottleneck_cap, dropout_p=cfg.segmenter.dropout)
    raise ValueError(f"unknown segmenter architecture '{arch}' (choose from {SEGMENTER_ARCHS})")


def segmenter_builder(arch, cfg):
    """A no-argument function that builds the segmenter `arch`, for this package or a MONAI baseline."""
    if arch in SEGMENTER_ARCHS:
        return lambda: build_segmenter(cfg, arch)
    from baselines.monai_models import BASELINES
    return lambda: BASELINES[arch][0](cfg)
