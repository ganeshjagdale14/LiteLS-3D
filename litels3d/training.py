"""The training loop for any segmentation network that maps a window to class logits.

Used for LiteLS-3D and for the MONAI baselines, so that every network is trained with exactly the same
data, augmentation, loss, optimizer and schedule (Section III-H).
"""
import os
import time

import torch

from .augment import augment_batch
from .losses import RegionDiceCELoss
from .metrics import REGIONS, dice, labels_to_regions
from .utils import load_checkpoint, save_checkpoint


def warmup_cosine(optimizer, epochs, warmup_epochs, start_factor):
    """Linear warm-up from start_factor x lr to lr, then cosine decay to zero (Eq. 16)."""
    warm = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=start_factor, end_factor=1.0,
                                             total_iters=warmup_epochs)
    cos = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs - warmup_epochs, 1))
    return torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warm, cos], milestones=[warmup_epochs])


def quick_dice(logits, labels):
    """Mean Dice over WT, TC and ET inside the window, used only to pick the best epoch."""
    pred, gt = torch.argmax(logits, dim=1).cpu().numpy(), labels.cpu().numpy()
    scores = []
    for b in range(pred.shape[0]):
        p, g = labels_to_regions(pred[b]), labels_to_regions(gt[b])
        scores += [dice(p[r], g[r]) for r in REGIONS]
    return sum(scores) / max(len(scores), 1)


def run_epoch(model, loader, criterion, optimizer, scaler, device, cfg, training):
    model.train(mode=training)
    total_loss = total_dice = 0.0
    n = skipped = 0
    for batch in loader:
        volume = batch["volume"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        if training and cfg.augmentation.enabled:
            volume, labels = augment_batch(volume, labels, cfg.augmentation)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast(device_type=device.type, enabled=cfg.training.amp):
            logits = model(volume)
            loss = criterion(logits, labels)
        if not torch.isfinite(loss):
            skipped += 1
            continue
        if training:
            if cfg.training.amp and device.type == "cuda":
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
                optimizer.step()
        total_loss += loss.item()
        total_dice += quick_dice(logits, labels)
        n += 1
    if skipped:
        print(f"  [{'train' if training else 'val'}] {skipped} batches skipped (non-finite loss)")
    return total_loss / max(n, 1), total_dice / max(n, 1), n / max(len(loader), 1)


def train_segmentation(model, train_loader, val_loader, cfg, run_dir, lr, device, meta=None, validate=None):
    """Trains for cfg.training.epochs, resumable; keeps checkpoint_latest.pt and checkpoint_best.pt in run_dir.
    validate: optional function model -> mean Dice that replaces the pass over val_loader (whole-volume control)."""
    t = cfg.training
    criterion = RegionDiceCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=t.weight_decay)
    scheduler = warmup_cosine(optimizer, t.epochs, t.warmup_epochs, t.warmup_start_factor)
    scaler = torch.amp.GradScaler("cuda", enabled=(t.amp and device.type == "cuda"))
    latest, best = os.path.join(run_dir, "checkpoint_latest.pt"), os.path.join(run_dir, "checkpoint_best.pt")
    start, extra = load_checkpoint(latest, model, optimizer, scheduler, scaler, map_location=device)
    best_dice = extra.get("best_val_dice", -1.0)
    meta = dict(meta or {}, n_params=sum(p.numel() for p in model.parameters()))
    print(f"[train] {meta.get('name', 'model')} | {meta['n_params']:,} parameters | epochs {start} -> {t.epochs} | {run_dir}")
    try:
        for epoch in range(start, t.epochs):
            t0, lr_now = time.time(), optimizer.param_groups[0]["lr"]
            tr_loss, tr_dice, _ = run_epoch(model, train_loader, criterion, optimizer, scaler, device, cfg, True)
            if validate is not None:
                va_loss, va_dice, va_frac = float("nan"), validate(model), 1.0
            else:
                va_loss, va_dice, va_frac = run_epoch(model, val_loader, criterion, optimizer, scaler, device, cfg, False)
            scheduler.step()
            print(f"[train] epoch {epoch:4d} | lr {lr_now:.2e} | train loss {tr_loss:.4f} dice {tr_dice:.4f} | "
                  f"val loss {va_loss:.4f} dice {va_dice:.4f} | {time.time() - t0:.0f}s")
            is_best = va_frac >= t.min_valid_fraction_for_best and va_dice > best_dice
            best_dice = max(best_dice, va_dice) if va_frac >= t.min_valid_fraction_for_best else best_dice
            state = dict(meta, best_val_dice=best_dice)
            save_checkpoint(latest, epoch, model, optimizer, scheduler, scaler, extra=state)
            if is_best:
                save_checkpoint(best, epoch, model, optimizer, scheduler, scaler, extra=state)
                print(f"[train]   new best (val dice {va_dice:.4f})")
    except KeyboardInterrupt:
        print("\n[train] interrupted; the last finished epoch is saved. Run the same command again to resume.")
