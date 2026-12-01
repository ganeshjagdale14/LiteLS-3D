import torch
import torch.nn as nn

from litels3d.config import load_config
from litels3d.flops import count_gmacs
from litels3d.models import build_localizer


def test_count_gmacs_single_convolution():
    conv = nn.Conv3d(2, 3, kernel_size=3, padding=1)
    x = torch.randn(1, 2, 4, 4, 4)
    # every output voxel of every output channel needs 2 x 27 multiply-accumulates
    assert abs(count_gmacs(conv, x) - 3 * 64 * 2 * 27 / 1e9) < 1e-15


def test_localizer_cost_per_pass():
    cfg = load_config()
    net = build_localizer(cfg)
    x = torch.randn(1, len(cfg.data.modalities), *cfg.localizer.input_size)
    # 1.438 GMACs per pass; four passes are 5.75 of the 67.7 GMACs per case in Table IV
    assert abs(count_gmacs(net, x) - 1.438) < 0.001
