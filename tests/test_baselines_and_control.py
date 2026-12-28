"""The two lightweight baselines and the whole-volume control."""
import numpy as np
import torch

from baselines.monai_models import BASELINES
from litels3d.config import load_config
from litels3d.models import build_segmenter
from litels3d.utils import count_parameters
from litels3d.wholevolume import gaussian_weights, patch_start, sliding_window_predict, window_starts

CFG = load_config()


def test_lightweight_parameter_counts():
    assert count_parameters(BASELINES["hdcnet"][0](CFG)) == 297_308
    assert count_parameters(BASELINES["dmfnet"][0](CFG)) == 3_875_890


def test_lightweight_output_shapes():
    x = torch.randn(1, 4, 48, 48, 48)
    with torch.no_grad():
        for name in ("hdcnet", "dmfnet"):
            assert BASELINES[name][0](CFG).eval()(x).shape == (1, 4, 48, 48, 48)


def test_a_brats_volume_needs_18_windows():
    assert np.prod([len(window_starts(n, 144)) for n in (240, 240, 155)]) == 18
    for size in (100, 144, 145, 180, 240):
        starts = window_starts(size, 144)
        assert starts[0] == 0 and starts[-1] == max(size - 144, 0)


def test_patch_contains_its_center():
    for center in ((150, 20, 100), (0, 0, 0), (239, 239, 154)):
        s = patch_start((240, 240, 155), center, (144, 144, 144))
        assert all(a <= c < a + 144 for a, c in zip(s, center)) and all(a >= 0 for a in s)


def test_gaussian_weights():
    w = gaussian_weights((16, 16, 16), torch.device("cpu"))
    assert float(w.max()) == 1.0 and float(w.min()) > 0


def test_sliding_window_shapes():
    net = build_segmenter(CFG).eval()
    raw = np.random.default_rng(0).random((4, 50, 44, 30), dtype=np.float32) + 0.1
    lab, n = sliding_window_predict(net, raw, (32, 32, 32), device=torch.device("cpu"))
    assert lab.shape == (50, 44, 30) and n == len(window_starts(50, 32)) * len(window_starts(44, 32))
