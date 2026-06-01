from __future__ import annotations

from pathlib import Path

import torch


def _state_dicts(items):
    return [item.state_dict() for item in items]


def _load_state_dicts(items, state_dicts):
    if not state_dicts:
        return
    for item, state_dict in zip(items, state_dicts):
        item.load_state_dict(state_dict)


def _atomic_torch_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def save_training_checkpoint(
    checkpoint_dir,
    model,
    optimizers,
    schedulers,
    epoch,
    best_valid_acc,
    valid_acc,
    test_acc,
    train_acc=None,
    args=None,
):
    checkpoint_dir = Path(checkpoint_dir)
    new_best_valid_acc = max(best_valid_acc, valid_acc)
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": _state_dicts(optimizers),
        "scheduler_state_dict": _state_dicts(schedulers),
        "best_valid_acc": new_best_valid_acc,
        "metrics": {
            "train_acc": train_acc,
            "valid_acc": valid_acc,
            "test_acc": test_acc,
        },
        "args": args or {},
    }

    last_path = checkpoint_dir / "checkpoint_last.pth"
    best_path = checkpoint_dir / "checkpoint_best.pth"
    _atomic_torch_save(payload, last_path)
    paths = {"last": last_path}
    if valid_acc >= best_valid_acc:
        _atomic_torch_save(payload, best_path)
        paths["best"] = best_path
    return paths


def load_training_checkpoint(checkpoint_path, model, optimizers, schedulers, map_location=None):
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    _load_state_dicts(optimizers, checkpoint.get("optimizer_state_dict"))
    _load_state_dicts(schedulers, checkpoint.get("scheduler_state_dict"))
    return checkpoint["epoch"] + 1, checkpoint.get("best_valid_acc", float("-inf"))

