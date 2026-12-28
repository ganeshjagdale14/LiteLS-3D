import torch

from litels3d.config import load_config
from litels3d.models import build_localizer, build_segmenter
from litels3d.utils import count_parameters

CFG = load_config()


def test_parameter_counts():
    assert count_parameters(build_localizer(CFG)) == 77_213
    assert count_parameters(build_segmenter(CFG)) == SEGMENTER_PARAMS


def test_output_shapes():
    with torch.no_grad():
        assert build_localizer(CFG).eval()(torch.randn(1, 4, 32, 32, 32)).shape == (1, 1, 32, 32, 32)
        assert build_segmenter(CFG).eval()(torch.randn(1, 4, 32, 32, 32)).shape == (1, 4, 32, 32, 32)


def test_depthwise_separable_ratio():
    """Eq. (9): for k = 3 and 64 channels the unit has 19x fewer weights than a standard convolution."""
    from litels3d.models.blocks import DSC3D
    dsc = count_parameters(DSC3D(64, 64))
    assert dsc == 27 * 64 + 64 * 64 == 5_824
    assert round(27 * 64 * 64 / dsc) == 19


SEGMENTER_PARAMS = 1_051_568          # 1.05M; with the localizer the pipeline has 1,128,781 (1.13M)
