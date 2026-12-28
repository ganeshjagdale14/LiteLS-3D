"""Trains the 77K-parameter localization network on the 64^3 cache (Section III-G).

    python scripts/train_localizer.py --set data.root=/data/BraTS2023-GLI

Resumable: stop with Ctrl+C and run the same command again. Checkpoints go to runs/localizer/.
Each epoch also reports on how many validation cases the padded box would cut into the tumor ('clipped').
"""
import argparse
import time
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from torch.utils.data import DataLoader

from litels3d.augment import augment_batch
from litels3d.config import add_config_args, from_args
from litels3d.data import LocalizerCacheDataset
from litels3d.geometry import pad_and_clip_box
from litels3d.localization import box_from_probability
from litels3d.losses import localizer_loss
from litels3d.models import build_localizer
from litels3d.splits import load_split
from litels3d.training import warmup_cosine
from litels3d.utils import count_parameters, get_device, load_checkpoint, save_checkpoint


def clipped(prob, gt_box, full_shape, cfg):
    lc = cfg.localizer
    raw = box_from_probability(prob, full_shape, lc.threshold, lc.min_component_voxels, lc.component_rel_size)
    if raw is None:
        return True
    b = pad_and_clip_box(raw, full_shape, lc.box_padding, tuple(lc.min_box_size))
    g = gt_box
    return min(g[0] - b[0], b[1] - g[1], g[2] - b[2], b[3] - g[3], g[4] - b[4], b[5] - g[5]) < 0


def main():
    p = add_config_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--run-name", default="localizer")
    args = p.parse_args()
    cfg = from_args(args)
    lt, device = cfg.localizer.training, get_device(cfg.inference.device)
    split = load_split(cfg)
    kw = dict(num_workers=cfg.training.num_workers, pin_memory=True)
    train = DataLoader(LocalizerCacheDataset(split["train"], cfg.cache_dir), batch_size=lt.batch_size, shuffle=True,
                       drop_last=True, **kw)
    val = DataLoader(LocalizerCacheDataset(split["val"], cfg.cache_dir), batch_size=lt.batch_size, shuffle=False, **kw)

    model = build_localizer(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lt.lr, weight_decay=lt.weight_decay)
    scheduler = warmup_cosine(optimizer, lt.epochs, lt.warmup_epochs, 0.05)
    amp = cfg.training.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    run_dir = os.path.join(cfg.output_dir, args.run_name)
    latest, best = os.path.join(run_dir, "checkpoint_latest.pt"), os.path.join(run_dir, "checkpoint_best.pt")
    start, extra = load_checkpoint(latest, model, optimizer, scheduler, scaler, map_location=device)
    best_dice = extra.get("best_val_dice", -1.0)
    print(f"[localizer] {count_parameters(model):,} parameters | epochs {start} -> {lt.epochs} | {run_dir}")
    try:
        for epoch in range(start, lt.epochs):
            t0 = time.time()
            model.train()
            tl, nb = 0.0, 0
            for batch in train:
                v, m = batch["volume"].to(device), batch["mask"].to(device)
                if lt.augment:
                    v, m = augment_batch(v, m, cfg.augmentation)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=amp):
                    logits = model(v)
                loss = localizer_loss(logits, m)
                if not torch.isfinite(loss):
                    continue
                if amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), lt.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), lt.grad_clip)
                    optimizer.step()
                tl, nb = tl + loss.item(), nb + 1
            model.eval()
            vl, dices, n_clip, n = 0.0, [], 0, 0
            with torch.no_grad():
                for batch in val:
                    v, m = batch["volume"].to(device), batch["mask"].to(device)
                    with torch.autocast(device_type=device.type, enabled=amp):
                        logits = model(v)
                    vl += localizer_loss(logits, m).item() * v.shape[0]
                    prob = torch.sigmoid(logits.float())
                    pb, mf = (prob[:, 0] > 0.5).float(), m.float()
                    inter = (pb * mf).sum(dim=(1, 2, 3))
                    dices.append(((2 * inter + 1) / (pb.sum(dim=(1, 2, 3)) + mf.sum(dim=(1, 2, 3)) + 1)).mean().item())
                    for b in range(v.shape[0]):
                        n_clip += clipped(prob[b, 0].cpu().numpy(), tuple(int(x) for x in batch["gt_box"][b]),
                                          tuple(int(x) for x in batch["full_shape"][b]), cfg)
                        n += 1
            scheduler.step()
            val_dice = float(np.mean(dices))
            print(f"[localizer] epoch {epoch:4d} | train {tl / max(nb, 1):.4f} | val {vl / max(n, 1):.4f} "
                  f"dice {val_dice:.4f} | clipped {n_clip}/{n} | {time.time() - t0:.0f}s")
            is_best = val_dice > best_dice
            best_dice = max(best_dice, val_dice)
            save_checkpoint(latest, epoch, model, optimizer, scheduler, scaler, extra={"best_val_dice": best_dice})
            if is_best:
                save_checkpoint(best, epoch, model, optimizer, scheduler, scaler, extra={"best_val_dice": best_dice})
    except KeyboardInterrupt:
        print("\n[localizer] interrupted; run the same command again to resume.")


if __name__ == "__main__":
    main()
