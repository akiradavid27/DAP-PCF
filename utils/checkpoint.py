"""
Checkpoint management for DAP-PCF.
Save and load model checkpoints with training state.
"""

import torch
from pathlib import Path


def save_checkpoint(
    model, optimizer, scheduler, epoch, best_metric, config, path,
):
    """Save a training checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "best_metric": best_metric,
        "config": config.to_dict() if hasattr(config, "to_dict") else config,
    }, path)
    print(f"[Checkpoint] Saved: {path} (epoch {epoch}, best={best_metric:.4f})")


def load_checkpoint(path, model, optimizer=None, scheduler=None, device="cpu"):
    """Load a training checkpoint."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler and ckpt.get("scheduler_state_dict"):
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    print(f"[Checkpoint] Loaded: {path} (epoch {ckpt['epoch']})")
    return ckpt["epoch"], ckpt.get("best_metric", 0.0)
