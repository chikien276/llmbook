"""Measure what the GPU actually sustains: bf16/fp32 matmul and causal SDPA attention."""
import time

import torch
import torch.nn.functional as F


def timeit(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters


def main():
    dev = "cuda"
    p = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    print(f"{p.name}  sm_{p.major}{p.minor}  VRAM free {free/2**30:.1f}/{total/2**30:.1f} GiB")

    for dtype, n in [(torch.float32, 4096), (torch.bfloat16, 8192), (torch.float16, 8192)]:
        a = torch.randn(n, n, device=dev, dtype=dtype)
        b = torch.randn(n, n, device=dev, dtype=dtype)
        s = timeit(lambda: a @ b)
        print(f"matmul {str(dtype):15s} {n}x{n}: {2 * n**3 / s / 1e12:6.1f} TFLOPS")
    torch.backends.cuda.matmul.allow_tf32 = True
    a = torch.randn(4096, 4096, device=dev)
    s = timeit(lambda: a @ a)
    print(f"matmul tf32            4096x4096: {2 * 4096**3 / s / 1e12:6.1f} TFLOPS")

    # Attention shaped like the V2 model: 12 heads x 64 dim, seq 512 / 1024
    for B, T in [(8, 512), (4, 1024)]:
        q, k, v = (torch.randn(B, 12, T, 64, device=dev, dtype=torch.bfloat16, requires_grad=True) for _ in range(3))
        fwd = lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True)
        s_f = timeit(fwd)
        def fb():
            fwd().sum().backward()
        s_fb = timeit(fb, iters=20)
        flops = 4 * B * 12 * T * T * 64 / 2  # causal: half the matrix
        print(f"SDPA causal B={B} T={T}: fwd {flops/s_f/1e12:5.1f} TFLOPS, fwd+bwd {3.5*flops/s_fb/1e12:5.1f} TFLOPS")


if __name__ == "__main__":
    main()
