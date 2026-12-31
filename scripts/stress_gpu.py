"""Sustained GPU stress with correctness checks.

Repeats the same matmuls and checks every result equals the first one bit-for-bit.
An unstable card (bad undervolt/OC, power issues) shows up as a CUDA fault OR as silent mismatches.
Usage: python scripts/stress_gpu.py [minutes]
"""
import sys
import time

import torch


def main(minutes: float):
    torch.manual_seed(0)
    cases = {
        "fp32": torch.randn(4096, 4096, device="cuda"),
        "bf16": torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16),
    }
    ref = {k: (a @ a) for k, a in cases.items()}
    torch.cuda.synchronize()
    end = time.time() + minutes * 60
    it = bad = 0
    last = time.time()
    while time.time() < end:
        for k, a in cases.items():
            for _ in range(20):
                out = a @ a
            if not torch.equal(out, ref[k]):
                bad += 1
                print(f"MISMATCH iter {it} {k}: max abs diff {(out.float() - ref[k].float()).abs().max().item()}")
        torch.cuda.synchronize()
        it += 1
        if time.time() - last > 30:
            last = time.time()
            print(f"{(minutes*60 - (end-time.time()))/60:4.1f} min, iters {it}, mismatches {bad}", flush=True)
    print(f"DONE: {it} iters, {bad} mismatches -> {'STABLE' if bad == 0 else 'UNSTABLE'}")


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 5)
