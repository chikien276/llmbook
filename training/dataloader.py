"""Deterministic, resumable batches from a uint16 token file.

The file is cut into non-overlapping windows of seq_len tokens (each read with one extra token for
the shifted target). Each epoch visits every window once in a random order, and that order is a pure
function of (seed, epoch). The loader's full state is therefore just (epoch, cursor): saving those
two integers is enough to resume on exactly the next batch, with no RNG state needed.
"""
from pathlib import Path

import numpy as np
import torch


class TokenLoader:
    def __init__(self, path: str | Path, seq_len: int, batch_size: int, seed: int = 0, device: str = "cpu"):
        self.path = str(path)
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.seed = seed
        self.device = device
        self.n_windows = (len(self.data) - 1) // seq_len
        if self.n_windows < batch_size:
            raise ValueError(f"{path}: only {self.n_windows} windows of {seq_len} tokens, need >= {batch_size}")
        self.epoch = 0
        self.cursor = 0
        self._perm_epoch = None
        self._perm = None

    @property
    def tokens_per_epoch(self) -> int:
        return self.n_windows * self.seq_len

    def _order(self) -> np.ndarray:
        if self._perm_epoch != self.epoch:
            self._perm = np.random.default_rng([self.seed, self.epoch]).permutation(self.n_windows)
            self._perm_epoch = self.epoch
        return self._perm

    def _gather(self, window_ids: np.ndarray):
        T = self.seq_len
        rows = np.stack([self.data[i * T : i * T + T + 1] for i in window_ids]).astype(np.int64)
        t = torch.from_numpy(rows)
        if self.device.startswith("cuda"):
            t = t.pin_memory().to(self.device, non_blocking=True)
        return t[:, :-1], t[:, 1:]

    def next_batch(self):
        if self.cursor + self.batch_size > self.n_windows:  # drop the ragged tail, start a new epoch
            self.epoch += 1
            self.cursor = 0
        ids = self._order()[self.cursor : self.cursor + self.batch_size]
        self.cursor += self.batch_size
        return self._gather(ids)

    def eval_batches(self, n_batches: int):
        """A fixed set of windows, evenly spaced through the file: the same every call."""
        n = min(n_batches * self.batch_size, self.n_windows)
        ids = np.linspace(0, self.n_windows - 1, n).astype(np.int64)
        for i in range(0, n - self.batch_size + 1, self.batch_size):
            yield self._gather(ids[i : i + self.batch_size])

    def state_dict(self) -> dict:
        return {"epoch": self.epoch, "cursor": self.cursor, "seed": self.seed,
                "n_windows": self.n_windows, "seq_len": self.seq_len, "batch_size": self.batch_size}

    def load_state_dict(self, s: dict):
        for k in ("seed", "n_windows", "seq_len", "batch_size"):
            if s[k] != getattr(self, k):
                raise ValueError(f"loader mismatch on resume: {k} was {s[k]}, now {getattr(self, k)}")
        self.epoch, self.cursor = s["epoch"], s["cursor"]
