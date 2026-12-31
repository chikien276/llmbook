"""Pretraining loop: bf16 autocast, AdamW, warmup + cosine, gradient accumulation and clipping, exact resume.

Usage (from the repo root):
  python -m training.trainer configs/model_20m.yaml            # fresh run (refuses to overwrite)
  python -m training.trainer configs/model_20m.yaml --resume   # continue from checkpoints/<run>/latest.pt
  python -m training.trainer configs/model_5m.yaml --set training.lr=1e-3 training.run_name=lr1e-3
  Ctrl+C saves latest.pt before exiting, so --resume picks up from the last completed step.
"""
import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from model import ModelConfig, Transformer

from .checkpoint import load_checkpoint, save_checkpoint, set_rng_state
from .dataloader import TokenLoader
from .optimizer import build_optimizer, lr_at

DEFAULTS = {
    "run_name": None,             # default: config file stem
    "batch_size": 32,             # micro-batch (sequences per forward pass)
    "grad_accum": 1,              # micro-batches per optimizer step
    "seq_len": None,              # default: model.max_seq_len
    "lr": 6e-4,
    "min_lr": 6e-5,
    "warmup_steps": 200,
    "total_tokens": None,         # sets max_steps = ceil(total_tokens / tokens_per_step)
    "max_steps": None,            # or set directly
    "weight_decay": 0.1,
    "beta1": 0.9,
    "beta2": 0.95,
    "grad_clip": 1.0,
    "precision": "bf16",          # bf16 | fp32
    "compile": False,             # torch.compile; needs Triton (unreliable on native Windows)
    "seed": 42,
    "log_interval": 10,
    "eval_interval": 250,
    "eval_batches": 20,
    "ckpt_interval": 500,
    "sample_prompts": ["Once upon a time"],
    "sample_tokens": 120,
    "checkpoint_dir": "checkpoints",
    "log_dir": "runs",
    "tensorboard": True,
}


def resolve(config: dict, config_name: str = "run") -> dict:
    cfg = copy.deepcopy(config)
    unknown = set(cfg.get("training", {})) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown training keys: {sorted(unknown)}")
    cfg["training"] = {**DEFAULTS, **cfg.get("training", {})}
    t = cfg["training"]
    t["run_name"] = t["run_name"] or config_name
    t["seq_len"] = t["seq_len"] or cfg["model"]["max_seq_len"]
    return cfg


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate(model, loader: TokenLoader, n_batches: int, autocast) -> float:
    model.eval()
    losses = []
    for x, y in loader.eval_batches(n_batches):
        with autocast():
            _, loss = model(x, y)
        losses.append(loss.float())
    model.train()
    return torch.stack(losses).mean().item()


@torch.no_grad()
def sample(model, tokenizer, prompts, n_tokens: int, device: str, autocast, seed: int) -> list[str]:
    """Fixed-seed samples, in a forked RNG so sampling never perturbs the training RNG streams."""
    model.eval()
    out = []
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.startswith("cuda") else []):
        torch.manual_seed(seed)
        for p in prompts:
            ids = torch.tensor([tokenizer.encode(p).ids], device=device)
            with autocast():
                gen = model.generate(ids, n_tokens, temperature=0.8, top_k=40, eos_id=0)
            out.append(tokenizer.decode(gen[0].tolist()))
    model.train()
    return out


def train(config: dict, *, config_name: str = "run", resume: bool = False, stop_after: int | None = None,
          device: str | None = None, quiet: bool = False) -> dict:
    """Run (or resume) training. Returns {"history": [...], "step": int, "best_val": float|None}.

    stop_after: save a checkpoint and return after this many completed optimizer steps, as if the
    process were killed there (used by the resume tests).
    """
    cfg = resolve(config, config_name)
    t = cfg["training"]
    log = (lambda *a: None) if quiet else (lambda *a: print(*a, flush=True))
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.startswith("cuda")
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    def autocast():
        enabled = t["precision"] == "bf16"
        return torch.autocast("cuda" if use_cuda else "cpu", dtype=torch.bfloat16, enabled=enabled)

    seed_everything(t["seed"])
    mcfg = ModelConfig(**cfg["model"])
    model = Transformer(mcfg).to(device)
    opt = build_optimizer(model, t["lr"], t["weight_decay"], (t["beta1"], t["beta2"]), fused=use_cuda)

    data_dir = Path(cfg["data"]["dir"])
    train_loader = TokenLoader(data_dir / "train.bin", t["seq_len"], t["batch_size"], t["seed"], device)
    val_loader = TokenLoader(data_dir / "val.bin", t["seq_len"], t["batch_size"], t["seed"], device)
    tokens_per_step = t["batch_size"] * t["grad_accum"] * t["seq_len"]
    max_steps = t["max_steps"] or math.ceil(t["total_tokens"] / tokens_per_step)

    ckpt_dir = Path(t["checkpoint_dir"]) / t["run_name"]
    latest = ckpt_dir / "latest.pt"
    step, history, best_val = 0, [], None
    if resume and latest.exists():
        ck = load_checkpoint(latest, map_location=device)
        if ck["config"]["model"] != cfg["model"]:
            raise ValueError("model config differs from the checkpoint's; refusing to resume")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        train_loader.load_state_dict(ck["loader"])
        step, history, best_val = ck["step"], ck["history"], ck["best_val"]
        set_rng_state(ck["rng"])
        log(f"resumed {latest} at step {step}/{max_steps} (epoch {train_loader.epoch}, cursor {train_loader.cursor})")
    elif latest.exists():
        raise FileExistsError(f"{latest} exists: pass --resume, or pick another training.run_name")
    elif resume:
        log(f"no checkpoint at {latest}; starting fresh")

    tokenizer = None
    if (data_dir / "tokenizer.json").exists():
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(data_dir / "tokenizer.json"))

    writer = None
    if t["tensorboard"] and not quiet:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(Path(t["log_dir"]) / t["run_name"]), purge_step=step or None)

    fwd_model = torch.compile(model) if t["compile"] else model
    flops_per_tok = model.flops_per_token(t["seq_len"])
    log(f"run {t['run_name']}: {model.num_params()/1e6:.2f}M params, device {device}, "
        f"{tokens_per_step:,} tokens/step, {max_steps:,} steps = {max_steps*tokens_per_step/1e6:,.0f}M tokens "
        f"({max_steps*tokens_per_step/train_loader.tokens_per_epoch:.2f} epochs)")

    def checkpoint(path=latest):
        save_checkpoint(path, model=model, optimizer=opt, step=step, loader_state=train_loader.state_dict(),
                        config=cfg, history=history, best_val=best_val)

    model.train()
    run_start, run_start_step = time.time(), step
    t_last, tok_since = time.time(), 0
    try:
        while step < max_steps:
            lr = lr_at(step, t["lr"], t["min_lr"], t["warmup_steps"], max_steps)
            for g in opt.param_groups:
                g["lr"] = lr
            loss_sum = torch.zeros((), device=device)
            for _ in range(t["grad_accum"]):
                x, y = train_loader.next_batch()
                with autocast():
                    _, loss = fwd_model(x, y)
                (loss / t["grad_accum"]).backward()
                loss_sum += loss.detach()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            tok_since += tokens_per_step

            if step % t["log_interval"] == 0 or step == 1 or step == max_steps:
                train_loss = (loss_sum / t["grad_accum"]).item()  # .item() syncs; only on log steps
                now = time.time()
                tok_s = tok_since / (now - t_last)
                t_last, tok_since = now, 0
                rate = (now - run_start) / max(1, step - run_start_step)
                eta_h = (max_steps - step) * rate / 3600
                mfu = tok_s * flops_per_tok / 71.3e12 if use_cuda else 0.0
                mem = torch.cuda.max_memory_allocated() / 2**30 if use_cuda else 0.0
                history.append({"step": step, "loss": train_loss, "lr": lr, "gnorm": gnorm.item(), "tok_s": tok_s})
                log(f"step {step:6d}/{max_steps} | loss {train_loss:.4f} | lr {lr:.2e} | gnorm {gnorm.item():5.2f} "
                    f"| {tok_s:8,.0f} tok/s | MFU {mfu:4.1%} | mem {mem:4.1f}G | ETA {eta_h:5.2f}h")
                if writer:
                    writer.add_scalar("train/loss", train_loss, step)
                    writer.add_scalar("train/lr", lr, step)
                    writer.add_scalar("train/grad_norm", gnorm.item(), step)
                    writer.add_scalar("perf/tokens_per_sec", tok_s, step)
                    writer.add_scalar("perf/mfu", mfu, step)
                    writer.add_scalar("perf/max_mem_gib", mem, step)
                    writer.add_scalar("train/tokens_seen", step * tokens_per_step, step)

            if step % t["eval_interval"] == 0 or step == max_steps:
                val = evaluate(fwd_model, val_loader, t["eval_batches"], autocast)
                improved = best_val is None or val < best_val
                best_val = min(val, best_val) if best_val is not None else val
                history.append({"step": step, "val_loss": val})
                log(f"  eval step {step}: val_loss {val:.4f} (ppl {math.exp(val):.2f}){'  *best*' if improved else ''}")
                if writer:
                    writer.add_scalar("val/loss", val, step)
                    writer.add_scalar("val/perplexity", math.exp(val), step)
                if improved:  # weights only (no optimizer): this is the file inference loads
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    torch.save({"model": model.state_dict(), "config": cfg, "step": step, "val_loss": val},
                               ckpt_dir / "best.pt")
                if tokenizer is not None and t["sample_prompts"]:
                    for s in sample(model, tokenizer, t["sample_prompts"], t["sample_tokens"], device, autocast, t["seed"]):
                        log("  sample: " + repr(s[:400]))
                        if writer:
                            writer.add_text("samples", s, step)

            if step % t["ckpt_interval"] == 0 or step == max_steps:
                checkpoint()
            if stop_after is not None and step >= stop_after:
                checkpoint()
                log(f"stopping after step {step} (stop_after)")
                break
    except KeyboardInterrupt:
        log(f"\ninterrupted: saving {latest} at step {step}")
        checkpoint()
    finally:
        if writer:
            writer.close()

    if step >= max_steps:
        (ckpt_dir / "history.json").write_text(json.dumps(history))
        log(f"done: {step} steps, best val_loss {best_val:.4f}, {(time.time()-run_start)/60:.1f} min this session")
    return {"history": history, "step": step, "best_val": best_val}


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    """--set training.lr=1e-3 model.n_layers=6  (values parsed as YAML)."""
    for item in overrides:
        key, _, raw = item.partition("=")
        *parents, leaf = key.split(".")
        node = cfg
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(raw)
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--stop-after", type=int, default=None, help="save and exit after this step (resume testing)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = ap.parse_args(argv)
    cfg = apply_overrides(yaml.safe_load(Path(args.config).read_text()), args.set)
    train(cfg, config_name=Path(args.config).stem, resume=args.resume, stop_after=args.stop_after, device=args.device)


if __name__ == "__main__":
    sys.exit(main())
