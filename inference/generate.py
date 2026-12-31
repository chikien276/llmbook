"""Sample from a trained checkpoint.

  python -m inference.generate checkpoints/model_20m/best.pt --prompt "Once upon a time" -n 3
  python -m inference.generate checkpoints/model_5m/best.pt --device cpu --temperature 0
"""
import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from model import ModelConfig, Transformer


def load(ckpt_path: str, device: str):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck["config"]
    model = Transformer(ModelConfig(**cfg["model"])).to(device).eval()
    model.load_state_dict(ck["model"])
    tok = Tokenizer.from_file(str(Path(cfg["data"]["dir"]) / "tokenizer.json"))
    return model, tok, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("-n", "--num-samples", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    model, tok, ck = load(args.checkpoint, args.device)
    print(f"{args.checkpoint}: step {ck.get('step')}, val_loss {ck.get('val_loss', float('nan')):.4f}\n")
    ids = torch.tensor([tok.encode(args.prompt).ids] * args.num_samples, device=args.device)
    eos = tok.token_to_id("<|endoftext|>")
    use_bf16 = args.device.startswith("cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        out = model.generate(ids, args.max_new_tokens, temperature=args.temperature, top_k=args.top_k, eos_id=eos)
    for i, row in enumerate(out.tolist()):
        if eos in row[ids.shape[1]:]:
            row = row[: ids.shape[1] + row[ids.shape[1]:].index(eos)]
        print(f"--- sample {i + 1} ---\n{tok.decode(row)}\n")


if __name__ == "__main__":
    main()
