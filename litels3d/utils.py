"""Small helpers: device, seeding, parameter counting, weights and resumable checkpoints."""
import hashlib
import os
import random

import numpy as np
import torch


def get_device(name="auto"):
    if name in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


# Keys that exist in the development checkpoints but not in the released architecture: the segmentation
# network had a 1x1x1 embedding head for an auxiliary loss that the final model did not use.
UNUSED_PREFIXES = ("embed_proj.",)


def extract_state_dict(obj):
    """State dict from a release file ({'state_dict': ...}), a training checkpoint ({'model_state': ...})
    or a bare state dict; unused development keys are dropped."""
    if isinstance(obj, dict) and "state_dict" in obj:
        sd = obj["state_dict"]
    elif isinstance(obj, dict) and "model_state" in obj:
        sd = obj["model_state"]
    else:
        sd = obj
    return {k: v for k, v in sd.items() if not k.startswith(UNUSED_PREFIXES)}


def load_weights(model, path, map_location="cpu"):
    obj = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(extract_state_dict(obj), strict=True)
    return model


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_checkpoint(path, epoch, model, optimizer, scheduler, scaler, extra=None):
    """Full training state (model, optimizer, scheduler, AMP scaler, RNG states), written atomically."""
    state = {
        "epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "rng_state_torch": torch.get_rng_state(),
        "rng_state_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "rng_state_numpy": np.random.get_state(), "rng_state_python": random.getstate(),
        "extra": extra or {},
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_checkpoint(path, model, optimizer=None, scheduler=None, scaler=None, map_location=None):
    """Resumes a training run. Returns (start_epoch, extra); (0, {}) if the file does not exist."""
    if not os.path.exists(path):
        return 0, {}
    state = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(state["model_state"])
    for obj, key in ((optimizer, "optimizer_state"), (scheduler, "scheduler_state"), (scaler, "scaler_state")):
        if obj is not None and state.get(key) is not None:
            obj.load_state_dict(state[key])
    if state.get("rng_state_torch") is not None:
        torch.set_rng_state(state["rng_state_torch"].cpu().to(torch.uint8))
    if state.get("rng_state_cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu().to(torch.uint8) for s in state["rng_state_cuda"]])
    if state.get("rng_state_numpy") is not None:
        np.random.set_state(state["rng_state_numpy"])
    if state.get("rng_state_python") is not None:
        random.setstate(state["rng_state_python"])
    print(f"[checkpoint] resumed from {path} at epoch {state['epoch'] + 1}")
    return state["epoch"] + 1, state.get("extra", {})
