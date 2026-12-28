import numpy as np

from litels3d.geometry import (bbox_from_mask, extract_window, pad_and_clip_box, paste_window, plan_window,
                               window_label, window_volume)


def test_bbox_and_padding():
    m = np.zeros((100, 100, 100), dtype=np.uint8)
    m[40:90, 30:50, 20:30] = 1
    box = bbox_from_mask(m)
    assert box == (40, 90, 30, 50, 20, 30)
    padded = pad_and_clip_box(box, m.shape, 0.18, (32, 32, 32))
    assert padded[0] == 40 - 9 and padded[1] == 90 + 9                         # 18% of 50 voxels = 9 per side
    assert padded[5] - padded[4] == 32                                          # 10 + 2 x 2 < 32: minimum size enforced


def test_window_is_native_when_box_fits():
    start, window = plan_window((50, 100, 60, 110, 40, 90), (144, 144, 144))
    assert window == (144, 144, 144)
    assert start == (int(round(75 - 72)), int(round(85 - 72)), int(round(65 - 72)))


def test_window_grows_for_large_box():
    _, window = plan_window((0, 200, 0, 100, 0, 100), (144, 144, 144))
    assert window == (200, 200, 200)


def test_extract_and_paste_round_trip():
    rng = np.random.default_rng(0)
    vol = rng.integers(0, 4, size=(60, 70, 50))
    start, window = (-5, 10, 20), (40, 40, 40)
    cut = extract_window(vol, start, window)
    assert cut[:5].sum() == 0                                                   # outside the volume -> zeros
    back = paste_window(cut, start, vol.shape)
    np.testing.assert_array_equal(back[0:35, 10:50, 20:50], vol[0:35, 10:50, 20:50])
    assert back[35:].sum() == 0


def test_window_tensors():
    vol = np.random.rand(4, 50, 50, 50).astype(np.float32)
    lab = np.random.randint(0, 4, size=(50, 50, 50))
    assert tuple(window_volume(vol, (0, 0, 0), (40, 40, 40), (32, 32, 32)).shape) == (4, 32, 32, 32)
    assert tuple(window_label(lab, (0, 0, 0), (32, 32, 32), (32, 32, 32)).shape) == (32, 32, 32)
