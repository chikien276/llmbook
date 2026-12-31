"""Trainer tests on CPU with a tiny model and synthetic data."""
import numpy as np
import pytest
import torch

from training.trainer import train
from training.dataloader import TokenLoader
from training.optimizer import lr_at


@pytest.fixture
def data_dir(tmp_path):
    rng = np.random.default_rng(0)
    # Learnable synthetic text: a repeating pattern with noise, so loss actually falls.
    base = np.tile(np.arange(1, 33, dtype=np.uint16), 400)
    noise = rng.integers(1, 64, size=base.size, dtype=np.uint16)
    tokens = np.where(rng.random(base.size) < 0.1, noise, base).astype(np.uint16)
    tokens.tofile(tmp_path / "train.bin")
    tokens[:3000].tofile(tmp_path / "val.bin")
    return tmp_path


def config(data_dir, tmp_path, **training):
    t = dict(batch_size=4, grad_accum=2, seq_len=32, lr=3e-3, min_lr=3e-4, warmup_steps=5, max_steps=30,
             precision="fp32", log_interval=1, eval_interval=10, eval_batches=2, ckpt_interval=7,
             sample_prompts=[], checkpoint_dir=str(tmp_path / "ckpt"), tensorboard=False, run_name="t")
    t.update(training)
    return {
        "model": dict(vocab_size=64, dim=32, n_layers=2, n_heads=4, n_kv_heads=2, ffn_hidden=64, max_seq_len=32),
        "data": {"dir": str(data_dir)},
        "training": t,
    }


def losses(history):
    return [(h["step"], h["loss"]) for h in history if "loss" in h]


def test_loss_decreases(data_dir, tmp_path):
    out = train(config(data_dir, tmp_path), device="cpu", quiet=True)
    ls = [l for _, l in losses(out["history"])]
    assert out["step"] == 30
    assert ls[-1] < ls[0] - 1.0, (ls[0], ls[-1])
    assert (tmp_path / "ckpt" / "t" / "best.pt").exists()


@pytest.mark.parametrize("stop_at", [7, 13])  # 7 = on a ckpt_interval boundary, 13 = off it
def test_resume_is_exact(data_dir, tmp_path, stop_at):
    """Train 30 steps straight vs. stop at `stop_at` + resume in a fresh call: identical losses."""
    full = train(config(data_dir, tmp_path, run_name="full"), device="cpu", quiet=True)

    cfg = config(data_dir, tmp_path, run_name="split")
    first = train(cfg, device="cpu", quiet=True, stop_after=stop_at)
    assert first["step"] == stop_at
    torch.manual_seed(1234)  # garbage the global RNG: resume must restore it from the checkpoint
    second = train(cfg, device="cpu", quiet=True, resume=True)
    assert second["step"] == 30

    assert losses(second["history"]) == losses(full["history"])  # bit-identical on CPU
    val_full = [h["val_loss"] for h in full["history"] if "val_loss" in h]
    val_split = [h["val_loss"] for h in second["history"] if "val_loss" in h]
    assert val_split == val_full


def test_refuses_to_overwrite(data_dir, tmp_path):
    cfg = config(data_dir, tmp_path, max_steps=3)
    train(cfg, device="cpu", quiet=True)
    with pytest.raises(FileExistsError):
        train(cfg, device="cpu", quiet=True)


def test_resume_rejects_changed_model(data_dir, tmp_path):
    cfg = config(data_dir, tmp_path, max_steps=10)
    train(cfg, device="cpu", quiet=True, stop_after=3)
    cfg["model"]["n_layers"] = 3
    with pytest.raises(ValueError, match="model config"):
        train(cfg, device="cpu", quiet=True, resume=True)


def test_loader_covers_epoch_once_and_resumes(data_dir):
    a = TokenLoader(data_dir / "train.bin", seq_len=32, batch_size=8, seed=3)
    n_batches = a.n_windows // 8
    seen = [a.next_batch()[0] for _ in range(n_batches)]
    starts = {tuple(x[:4].tolist()) for b in seen for x in b}
    assert a.epoch == 0
    a.next_batch()
    assert a.epoch == 1  # rolled over, ragged tail dropped

    b = TokenLoader(data_dir / "train.bin", seq_len=32, batch_size=8, seed=3)
    for _ in range(5):
        b.next_batch()
    c = TokenLoader(data_dir / "train.bin", seq_len=32, batch_size=8, seed=3)
    c.load_state_dict(b.state_dict())
    xb, yb = b.next_batch()
    xc, yc = c.next_batch()
    assert torch.equal(xb, xc) and torch.equal(yb, yc)
    assert torch.equal(xb[:, 1:], yb[:, :-1])  # targets are inputs shifted by one
    assert len(starts) > 1


def test_lr_schedule():
    assert lr_at(0, 1.0, 0.1, 10, 100) == pytest.approx(0.1)
    assert lr_at(9, 1.0, 0.1, 10, 100) == pytest.approx(1.0)
    assert lr_at(55, 1.0, 0.1, 10, 100) == pytest.approx(0.55)  # cosine midpoint
    assert lr_at(100, 1.0, 0.1, 10, 100) == pytest.approx(0.1)
    vals = [lr_at(s, 1.0, 0.1, 10, 100) for s in range(10, 101)]
    assert all(a >= b for a, b in zip(vals, vals[1:]))
