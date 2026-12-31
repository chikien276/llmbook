"""GPU sanity checks for the model, before the real trainer exists.

  overfit: train on ONE fixed batch of real TinyStories text until loss ~0. If this fails, the bug
           is in the model/loss/optimizer wiring, not in data or hyperparameters.
  bench:   random tokens, measure tokens/s, MFU and peak VRAM per micro-batch size.

Usage:
  python scripts/sanity_train.py overfit --config configs/model_20m.yaml
  python scripts/sanity_train.py bench   --config configs/model_100m.yaml --batch 4 8 16
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import ModelConfig, Transformer  # noqa: E402

PEAK_BF16_TFLOPS = 71.3  # measured with scripts/bench_gpu.py on this 3080 Ti at stock clocks


def make_model(cfg_path: str) -> Transformer:
    torch.manual_seed(42)
    cfg = ModelConfig.from_yaml(cfg_path)
    m = Transformer(cfg).cuda()
    print(f"{cfg_path}: {m.num_params()/1e6:.2f}M params")
    return m


def optimizer(m: Transformer, lr: float):
    # No weight decay on norms (1-D params); decay matrices and embeddings.
    decay = [p for p in m.parameters() if p.dim() >= 2]
    no_decay = [p for p in m.parameters() if p.dim() < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95), fused=True,
    )


def overfit(args):
    from tokenizers import Tokenizer

    m = make_model(args.config)
    data = np.memmap(Path(args.data) / "val.bin", dtype=np.uint16, mode="r")
    B, T = 8, 256
    chunk = torch.from_numpy(data[: B * T + 1].astype(np.int64))
    x = chunk[:-1].view(B, T).cuda()
    y = chunk[1:].view(B, T).cuda()
    opt = optimizer(m, args.lr)
    print(f"initial loss expected ≈ ln({m.cfg.vocab_size}) = {np.log(m.cfg.vocab_size):.3f}")
    t0 = time.time()
    for step in range(args.steps + 1):
        lr = args.lr * min(1.0, (step + 1) / 20)  # 20-step warmup
        for g in opt.param_groups:
            g["lr"] = lr
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = m(x, y)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 25 == 0:
            print(f"step {step:4d}  loss {loss.item():.4f}  grad_norm {gnorm.item():.3f}  {time.time()-t0:.1f}s")
    final = loss.item()

    # Memorized? Greedy continuation of the first row's prefix should reproduce the batch text.
    tok = Tokenizer.from_file(str(Path(args.data) / "tokenizer.json"))
    m.eval()
    prefix = x[:1, :16]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = m.generate(prefix, max_new_tokens=48, temperature=0)
    match = (out[0, 16:64] == x[0, 16:64]).float().mean().item()
    print("\nprefix   :", repr(tok.decode(prefix[0].tolist())))
    print("generated:", repr(tok.decode(out[0, 16:].tolist())))
    print("target   :", repr(tok.decode(x[0, 16:64].tolist())))
    print(f"\nfinal loss {final:.4f}, greedy token match {match:.0%} -> {'PASS' if final < 0.1 and match > 0.9 else 'FAIL'}")


def bench(args):
    m = make_model(args.config)
    T = m.cfg.max_seq_len
    fpt = m.flops_per_token(T)
    opt = optimizer(m, 3e-4)
    for B in args.batch:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            x = torch.randint(0, m.cfg.vocab_size, (B, T), device="cuda")
            y = torch.randint(0, m.cfg.vocab_size, (B, T), device="cuda")
            def step():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = m(x, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            for _ in range(3):
                step()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(args.iters):
                step()
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / args.iters
            tps = B * T / dt
            mfu = tps * fpt / (PEAK_BF16_TFLOPS * 1e12)
            peak = torch.cuda.max_memory_allocated() / 2**30
            print(f"B={B:3d} T={T}: {tps:9,.0f} tok/s  MFU {mfu:5.1%}  peak VRAM {peak:5.2f} GiB  {dt*1000:6.1f} ms/step")
        except torch.OutOfMemoryError:
            print(f"B={B:3d} T={T}: OOM")
            opt.zero_grad(set_to_none=True)
            break
        finally:
            x = y = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["overfit", "bench"])
    ap.add_argument("--config", default="configs/model_20m.yaml")
    ap.add_argument("--data", default="data_cache/tinystories")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, nargs="+", default=[4, 8, 16, 32])
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    overfit(args) if args.mode == "overfit" else bench(args)


if __name__ == "__main__":
    main()
