"""The complete LiteLS-3D inference: localize -> native window -> segment -> paste back (Fig. 1).

Everything after the host-to-device copy runs on the device (GPU when available), including the
z-score normalization, the down-sampling for the localizer, the window cut and the paste. On the test
set this gives the same predictions as a CPU implementation of the same steps (voxel agreement >= 0.999999).
"""
import numpy as np
import torch
import torch.nn.functional as F

from .geometry import pad_and_clip_box, plan_window
from .localization import box_from_probability, predict_probability
from .models import build_localizer, build_segmenter
from .utils import get_device, load_weights


class LiteLS3D:
    """seg_nets: one network, or several whose softmax probabilities are averaged (the ensemble)."""

    def __init__(self, cfg, localizer, seg_nets, device=None, amp=None):
        self.cfg = cfg
        self.device = device or get_device(cfg.inference.device)
        self.localizer = localizer.to(self.device).eval()
        self.seg_nets = [n.to(self.device).eval() for n in (seg_nets if isinstance(seg_nets, (list, tuple)) else [seg_nets])]
        self.amp = cfg.inference.amp if amp is None else amp
        self.window_size = tuple(cfg.segmenter.window)

    @classmethod
    def from_weights(cls, cfg, localizer_path, segmenter_paths, device=None, amp=None, segmenter_builder=None):
        loc = load_weights(build_localizer(cfg), localizer_path)
        builder = segmenter_builder or (lambda: build_segmenter(cfg))
        paths = [segmenter_paths] if isinstance(segmenter_paths, str) else list(segmenter_paths)
        return cls(cfg, loc, [load_weights(builder(), p) for p in paths], device=device, amp=amp)

    def _normalize(self, x):
        for c in range(x.shape[0]):
            m = x[c] > 0
            if m.any():
                v = x[c][m]
                mu, sd = v.mean(), v.std(unbiased=False)
                if sd > 0:
                    x[c] = (x[c] - mu) / sd
        return x

    def box_and_probability(self, x):
        """Padded box (Eq. 4) and the localizer's 64^3 probability map, from a normalized (C, D, H, W) tensor."""
        lc = self.cfg.localizer
        full_shape = tuple(x.shape[1:])
        small = F.interpolate(x.unsqueeze(0), size=tuple(lc.input_size), mode="trilinear", align_corners=False)
        prob = predict_probability(self.localizer, small, tta=lc.tta)
        raw = box_from_probability(prob, full_shape, lc.threshold, lc.min_component_voxels, lc.component_rel_size)
        if raw is None:                       # nothing found: the whole volume
            raw = (0, full_shape[0], 0, full_shape[1], 0, full_shape[2])
        return pad_and_clip_box(raw, full_shape, lc.box_padding, tuple(lc.min_box_size)), prob

    def box(self, x):
        """Padded box (Eq. 4) from a normalized (C, D, H, W) tensor on the device."""
        return self.box_and_probability(x)[0]

    def normalized(self, raw):
        """The (C, D, H, W) numpy array from disk as a normalized tensor on the device."""
        return self._normalize(torch.from_numpy(np.ascontiguousarray(raw, dtype=np.float32)).to(self.device, copy=True))

    @torch.no_grad()
    def predict(self, raw, box=None, return_probabilities=False, each_member=False):
        """raw: (C, D, H, W) float32 numpy array as loaded from disk (NOT normalized).

        box: optional padded box to use instead of the localizer (e.g. the ground-truth box, for analysis).
        Returns the label map (D, H, W) in BraTS coding; with each_member=True, a list with one label map per
        network followed by the ensemble (if there are several networks).
        """
        x = self.normalized(raw)
        full_shape = tuple(x.shape[1:])
        if box is None:
            box = self.box(x)
        start, window = plan_window(box, self.window_size)
        vol_sl, win_sl = [], []
        for a in range(3):
            lo, hi = max(start[a], 0), min(start[a] + window[a], full_shape[a])
            vol_sl.append(slice(lo, hi))
            win_sl.append(slice(lo - start[a], hi - start[a]))
        cut = torch.zeros((x.shape[0],) + tuple(window), device=self.device, dtype=x.dtype)
        cut[(slice(None),) + tuple(win_sl)] = x[(slice(None),) + tuple(vol_sl)]
        inp = cut.unsqueeze(0)
        if tuple(window) != self.window_size:
            inp = F.interpolate(inp, size=self.window_size, mode="trilinear", align_corners=False)

        use_amp = bool(self.amp) and self.device.type == "cuda"
        with torch.autocast(device_type=self.device.type, enabled=use_amp):
            probs = [torch.softmax(net(inp)[0].float(), dim=0) for net in self.seg_nets]
        members = probs + ([torch.stack(probs).mean(dim=0)] if len(probs) > 1 else [])
        outputs = []
        for p in members:
            lab = torch.argmax(p, dim=0)
            if tuple(window) != self.window_size:
                lab = F.interpolate(lab[None, None].float(), size=tuple(window), mode="nearest")[0, 0].long()
            full = torch.zeros(full_shape, device=self.device, dtype=torch.uint8)
            full[tuple(vol_sl)] = lab[tuple(win_sl)].to(torch.uint8)
            outputs.append(full.cpu().numpy().astype(np.int64))
        result = outputs if each_member else outputs[-1]
        if return_probabilities:
            return result, members[-1].cpu().numpy(), (start, window, box)
        return result
