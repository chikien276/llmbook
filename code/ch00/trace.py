"""Read-only CPU trace for the local tiny-llm architecture."""
import argparse
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import torch
from tokenizers import Tokenizer


def main():
    here = Path(__file__).resolve().parents[2]
    sibling = here.parent / "mtg" / "tiny-llm"
    root = Path(os.getenv("TINY_LLM", sibling if sibling.exists() else here))
    sys.path.insert(0, str(root.resolve()))
    from model import ModelConfig, Transformer

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=root / "configs/model_5m.yaml")
    parser.add_argument("--tokenizer", type=Path, default=root / "data_cache/tinystories/tokenizer.json")
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    tok = Tokenizer.from_file(str(args.tokenizer))
    cfg = ModelConfig.from_yaml(args.config)
    if tok.get_vocab_size() != cfg.vocab_size:
        parser.error("Tokenizer and model vocabulary sizes differ")
    torch.manual_seed(0)
    model = Transformer(cfg).eval()
    if args.weights:
        if args.weights.suffix == ".safetensors":
            from safetensors.torch import load_file
            state = load_file(args.weights)
        else:
            state = torch.load(args.weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state.get("model", state))
        print("Loaded", args.weights)
        if "step" in state:
            print("training step", state["step"])
    else:
        print("UNTRAINED random initialization")

    encoded = tok.encode("The sun came out.")
    print([(tok.decode([i]), i) for i in encoded.ids])
    ids = torch.tensor([encoded.ids])
    x, y = ids[:, :-1], ids[:, 1:]
    print("inputs", x.tolist(), "targets", y.tolist())

    def show(module, inputs, output):
        print(type(module).__name__, tuple(output.shape), output[0, -1, :3].tolist())

    for layer in [model.tok_emb, *model.layers, model.norm]:
        layer.register_forward_hook(show)
    with torch.no_grad():
        logits, loss = model(x, y)
        scores = logits[0, -1]
        probs = scores.softmax(-1)
        best = scores.argmax().item()
        print("top ID, piece, score, share", best, ascii(tok.decode([best])), scores[best].item(), probs[best].item())
        print("last target share", probs[y[0, -1]].item(), "mean loss", loss.item())


if __name__ == "__main__":
    main()
