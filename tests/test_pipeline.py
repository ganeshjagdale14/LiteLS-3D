import numpy as np
import torch

from litels3d.config import load_config
from litels3d.models import build_localizer, build_segmenter
from litels3d.pipeline import LiteLS3D

CFG = load_config(overrides=["segmenter.window=[48,48,48]", "inference.device=cpu"])


def synthetic_case(shape=(96, 96, 80), seed=0):
    rng = np.random.default_rng(seed)
    raw = np.zeros((4,) + shape, dtype=np.float32)
    raw[:, 10:-10, 10:-10, 8:-8] = rng.random((4, shape[0] - 20, shape[1] - 20, shape[2] - 16)) + 1.0
    return raw


def test_end_to_end_single_and_ensemble():
    torch.manual_seed(0)
    model = LiteLS3D(CFG, build_localizer(CFG), [build_segmenter(CFG), build_segmenter(CFG)])
    raw = synthetic_case()
    outs = model.predict(raw, each_member=True)
    assert len(outs) == 3                                                       # two members + ensemble
    for o in outs:
        assert o.shape == raw.shape[1:] and set(np.unique(o)) <= {0, 1, 2, 3}
    gt_box = (30, 60, 30, 60, 30, 50)
    assert model.predict(raw, box=gt_box).shape == raw.shape[1:]


def test_input_is_not_modified():
    model = LiteLS3D(CFG, build_localizer(CFG), build_segmenter(CFG))
    raw = synthetic_case()
    copy = raw.copy()
    model.predict(raw)
    np.testing.assert_array_equal(raw, copy)
