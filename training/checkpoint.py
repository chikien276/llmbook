"""Checkpoints that make a resumed run continue exactly where it stopped.

A checkpoint holds model weights, AdamW moments, the step counter (the LR schedule is a pure function
of step), the data loader's (epoch, cursor), all RNG states, the full config and the metric history.
Files are written to a temp name and renamed, so a crash mid-save never leaves a corrupt "latest".
"""
import os
import random
from pathlib import Path

import numpy as np
import torch


def rng_state() -> dict:
    s = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def set_rng_state(s: dict):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    # RNG states must be CPU ByteTensors, even when the checkpoint was loaded with map_location="cuda".
    torch.set_rng_state(s["torch"].cpu())
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in s["cuda"]])


def save_checkpoint(path: Path, *, model, optimizer, step: int, loader_state: dict, config: dict,
                    history: list, best_val: float | None):
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,  # number of optimizer steps completed
        "loader": loader_state,
        "rng": rng_state(),
        "config": config,
        "history": history,
        "best_val": best_val,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: Path, map_location="cpu") -> dict:
    # weights_only=False: the file also stores numpy RNG state and plain-python history. Only load
    # checkpoints this project wrote.
    return torch.load(path, map_location=map_location, weights_only=False)


def prune_checkpoints(ckpt_dir: Path, keep: int):
    """Keep the newest `keep` step_*.pt files; latest.pt and best.pt are never pruned."""
    steps = sorted(ckpt_dir.glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    for p in steps[:-keep] if keep > 0 else []:
        p.unlink()
