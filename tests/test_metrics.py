import numpy as np

from litels3d.lesionwise import lesionwise_scores, remove_small_components
from litels3d.metrics import dice, hd95, voxel_metrics
from litels3d.stats import holm


def cube(shape, lo, hi):
    m = np.zeros(shape, dtype=bool)
    m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
    return m


def test_dice_and_hd95():
    a = cube((40, 40, 40), (10, 10, 10), (20, 20, 20))
    assert dice(a, a) == 1.0 and hd95(a, a) == 0.0
    assert dice(np.zeros_like(a), np.zeros_like(a)) == 1.0
    assert np.isnan(hd95(a, np.zeros_like(a)))
    b = cube((40, 40, 40), (12, 10, 10), (22, 20, 20))
    assert abs(dice(a, b) - 0.8) < 1e-6
    assert hd95(a, b) == 2.0


def test_lesionwise_false_positive_and_miss():
    gt = cube((60, 60, 60), (10, 10, 10), (20, 20, 20))
    fp = cube((60, 60, 60), (40, 40, 40), (45, 45, 45))
    d, h, n_les, n_fp = lesionwise_scores(gt | fp, gt)
    assert (n_les, n_fp) == (1, 1) and abs(d - 0.5) < 1e-6 and abs(h - 374.0 / 2) < 1e-6
    d, h, _, _ = lesionwise_scores(np.zeros_like(gt), gt)
    assert d == 0.0 and h == 374.0
    tiny = cube((60, 60, 60), (10, 10, 10), (13, 13, 13))                        # 27 voxels < 50: ignored
    assert lesionwise_scores(np.zeros_like(tiny), tiny)[:2] == (1.0, 0.0)


def test_cleanup_keeps_labels_nested():
    pred = np.zeros((40, 40, 40), dtype=np.int64)
    pred[5:15, 5:15, 5:15] = 2
    pred[8:12, 8:12, 8:12] = 3                                                  # 64-voxel ET component
    out = remove_small_components(pred, 200, 200, 200)
    assert (out == 3).sum() == 0                                                # small ET -> core -> edema
    assert (out == 2).sum() == 1000                                             # the tumor itself stays


def test_voxel_metrics_columns():
    lab = np.zeros((20, 20, 20), dtype=np.int64)
    lab[5:10, 5:10, 5:10] = 1
    row = voxel_metrics(lab, lab)
    assert row["WT_dice"] == 1.0 and row["ET_dice"] == 1.0 and row["ET_hd95"] == 0.0


def test_holm():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
