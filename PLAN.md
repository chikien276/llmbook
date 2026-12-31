# tiny-llm — working plan (revised, no Mac)

Everything runs on two machines: a desktop with a GPU and a
shared Linux server for CPU-heavy data work.

## Machines

| Machine | Role |
| --- | --- |
| **Desktop**: Ryzen 9 7900X, RTX 3080 Ti 12 GB, 31 GB RAM, Win 11 | Development, debugging, training, inference, eval. Repo lives at `E:\llmbook` |
| **Dell R630**: 2× Xeon E5-2680 v4 = **28 cores / 56 threads** (Broadwell, 2016, AVX2, no AVX-512), 62 GB RAM, Ubuntu 22.04, Python 3.10 (no uv), 1.5 TB free on `/` + 753 GB free on `/home` (separate disk) | Data work: FineWeb-Edu download, cleaning, dedup, tokenizing. Checkpoint backups. **Shared with other services**: run jobs with `nice -n 19 ionice -c3`, cap worker count and memory, and work under `/home` |

What the Mac used to cover, and where it goes now:
- Model implementation and debugging → desktop (VS Code + the same venv used for training).
- Inference testing → desktop GPU. CPU inference on the Dell is a useful check that the model runs without CUDA.
- Apple MLX experiments → dropped. Later, export to GGUF and run it with llama.cpp on the desktop or the Dell.

What this changes:
- **The GPU can't train and debug at the same time.** While a long run is going, do debugging on CPU
  or with tiny configs (`--device cpu`), or pause the run: checkpoint resume is required anyway.
- **Native Windows first, WSL2 if needed.** PyTorch CUDA works on native Windows. `torch.compile`
  needs Triton, which is less reliable on Windows; if compile turns out to be worth it (~1.3–1.5× on
  the 100M model), move training into the existing Ubuntu WSL2 distro and keep data on its ext4
  disk, not `/mnt/e`.
- **RAM is 31 GB**, at the bottom of the recommended range. Fine for memmapped uint16 shards. Do the
  big dataset preprocessing on the Dell, not here.
- The display runs on the same GPU (about 1.8 GB already in use), so plan for about 10 GB of usable VRAM.

## Stages (unchanged in substance)

| Model | Params | Tokens | Data | Purpose |
| --- | --- | --- | --- | --- |
| V0 | ~5M | ~10M | TinyStories | Check the pipeline end to end |
| V1 | ~20M | 100–500M | TinyStories | Coherent generation, checkpoint and resume |
| V2 | ~100M | 1–2B | FineWeb-Edu mix (prepared on the Dell) | General base model, then SFT |

## RESOLVED (2026-12-31): GPU instability was the MSI Afterburner undervolt

After resetting Afterburner to stock (core +0, no curve), `scripts/stress_gpu.py 5` ran 692 iterations
with 0 bit-mismatches and no faults. Before the reset, 200 matmuls always failed. Keep the card at stock for
training. If you want an undervolt back, validate it with `stress_gpu.py 30`, not a game. The card
reached 80 °C at 317 W under load, with the temp limit at 83 °C, so watch for thermal throttling
on long runs.

Measured (stock, `scripts/bench_gpu.py`): bf16 matmul 71 TFLOPS, tf32 33, fp32 25; causal SDPA
fwd+bwd 18–23 TFLOPS. Back-of-envelope for the 100M model at 30–40% utilization: about 30–40K
tokens/s, so roughly 15–20 h for 2B tokens. Measure the real figure on Day 7.

### Original blocker notes

- Repeated 4096² fp32 matmuls → `cudaErrorIllegalAddress`. Single launches pass.
- Driver log: Xid 13 "Graphics SM Warp Exception… Out Of Range Address" on GPC 4 (today) and
  GPC 2 (2026-12-05). The fault lands on different SMs each time.
- Machine crashed at 18:12 with bugcheck **0x119 VIDEO_SCHEDULER_INTERNAL_ERROR**
  (minidump saved locally).
- 7 unclean shutdowns with no bugcheck since 2026-11-02 (Kernel-Power 41).
- Card runs a 400 W default power limit with a 2100 MHz max boost.

Most likely hardware or power: clocks or voltage at the edge, PSU transients, or a degrading GPU.
Test order: clock lock + 300 W power limit → normal-BIOS switch → own PCIe cables per 8-pin → clean
driver install / torch cu130. Don't start long runs until a 30-min stress test passes.

## Two-week checklist

**Day 1–2: environment and data**
- [x] Repo scaffold, uv env, CUDA PyTorch
- [x] GPU benchmark (bf16 matmul TFLOPS, SDPA): `scripts/bench_gpu.py`, `scripts/stress_gpu.py`
- [x] Download TinyStories, train an 8K BPE tokenizer on the train split only
- [x] Tokenize into uint16 `.bin` shards with EOS between documents: `data/prepare_tinystories.py`
      → train 457.5M tokens / 2.12M docs, val 4.6M tokens / 22K docs, 4.15 chars/token,
      `<|endoftext|>`=0 plus reserved chat tokens 1–4. Note: `tokenizers` is pinned `<1` because 1.0 removed training.

**Day 3–4: Transformer**
- [x] Embedding, RoPE, causal SDPA attention (+GQA), RMSNorm, SwiGLU, tied head: `model/`
- [x] Unit tests: shapes, causality, SDPA vs naive attention, RoPE relativity, loss ≈ ln(V) at init,
      grads, param counts (17 tests, `uv run pytest`)
- [x] Overfit a single batch: 20M model, loss 9.09 → 0.0007 in 300 steps, 100% greedy reproduction
      (`scripts/sanity_train.py overfit`)

Measured throughput (eager, bf16 autocast, fused AdamW, T=512, `scripts/sanity_train.py bench`):

| Model | Micro-batch | tok/s | MFU | Peak VRAM |
| --- | --- | --- | --- | --- |
| 100M | 16 | 35.9K | 31% | 7.0 GiB |
| 100M | 24 | 42.2K | 36% | 9.9 GiB |
| 100M | 32 | 24.1K | 21% | 12.7 GiB (over VRAM, spills to system RAM) |
| 20M | 32 | 139K | 27% | 5.3 GiB |

→ 100M on 2B tokens ≈ 13–15 h; 20M on one TinyStories epoch (458M tokens) ≈ 55 min.
Use micro-batch 16 (safe headroom) or 24 (fastest, ~1 GiB spare) for 100M. Turn off "CUDA – Sysmem
Fallback Policy" in the NVIDIA Control Panel so that running out of VRAM raises an OOM error instead
of silently running 2× slower.

**Day 5–6: first models**
- [x] Trainer: bf16 autocast, AdamW, cosine + warmup, grad clip, grad accumulation: `python -m training.trainer <config> [--resume]`
- [x] Checkpoints hold model + optimizer + step + RNG + data (epoch, cursor). On CPU, resume is
      bit-identical (`tests/test_trainer.py`). On GPU, stop at step 700 + resume matched the
      uninterrupted run within 0.0005 loss, the same as GPU nondeterminism between two uninterrupted runs.
- [x] Train V0, then V1; generate samples (`python -m inference.generate checkpoints/<run>/best.pt`)

| Run | Params | Tokens | Time | Throughput | Final val loss (ppl) |
| --- | --- | --- | --- | --- | --- |
| V0 `model_5m` | 5.3M | 50M | 1.9 min | ~465K tok/s | 1.990 (7.32) |
| V1 `model_20m` | 20.9M | 457M (1 epoch) | 55 min | ~140K tok/s | 1.386 (4.00) |

V1 writes grammatical, mostly coherent stories with dialogue and a moral. It still loses track of
who is who: "The little dragon was afraid of the dragon". Val loss was still falling at the end
(1.3915 → 1.3858 over the last 947 steps), so a second epoch or a bigger model would help.

Heat: the 80% GPU power limit (320 W) costs about 5% throughput and runs 5 °C cooler. Try a validated
mild undervolt before the 100M run (see the RESOLVED notes above).

**Day 7–11: general pretraining**
- [ ] On the Dell: FineWeb-Edu sample-10BT subset + mix, cleaning, dedup, 16K tokenizer, shards
      → `data/build_mix.py` + `configs/data_mix.yaml` (fineweb-edu 1.4B, wikipedia 300M, open-web-math 100M,
      codeparrot Python 100M, TinyStories 100M). Stages: fetch/clean (NFKC except code, email/IP scrub,
      length, alpha and dup-line filters), dedup (exact + MinHash LSH, 16×8 bands, ≈0.7 Jaccard), split by
      content hash (0.5% val, 0.5% test), 16K byte-level BPE with single-digit tokens, uint16 shards.
      Runs on the Dell via `data/run_mix_dell.sh` (24 GB memory cap, nice 19, ionice idle) in tmux session `mix`.
      The smoke test was identical on the desktop and the Dell. The full build was started 2026-12-31 22:52.
- [x] Copy the shards to the desktop (4 GB for 2B tokens). Full build: 33.7 min on the Dell, 4.26M docs →
      4.13M after dedup (96.8K exact, 33.3K near dups), every source met its budget, SHA-256 verified after copy.
- [ ] Full 100M run, started 2027-01-01 just after midnight: display moved to the Ryzen iGPU (frees ~2.6 GB of 3080 Ti VRAM),
      Afterburner Profile 4 (850 mV / 1,800 MHz / 80% power, validated by a 30-min stress test + 5M run),
      batch 24 × accum 21 = 258K tokens/step, 7,751 steps. Measured 50.3K tok/s (vs 46.4K at batch 16 with
      the desktop on the dGPU), 1,800 MHz at ~265 W, 75 °C, 11.2 of 12 GB VRAM, ETA ~11 h.
      Resume after any interruption: `python -m training.trainer configs/model_100m.yaml --resume`

**Day 12–14: post-training and serving**
- [ ] SFT dataset (10–50K examples) and loss masking on the prompt
- [ ] KV-cache generation, FastAPI server, CLI chat
- [ ] lm-evaluation-harness (LAMBADA, HellaSwag, ARC-Easy)
