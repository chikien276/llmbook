"""Download TinyStories, train a byte-level BPE tokenizer on the train split, write uint16 token shards.

Outputs (in data_cache/tinystories/):
  tokenizer.json   - HF tokenizers file
  train.bin        - uint16 token ids, documents separated by <|endoftext|>
  val.bin          - same for the validation split
  meta.json        - vocab size, token counts, special-token ids

Usage: python data/prepare_tinystories.py [--vocab 8192]
(Named prepare_*, not tokenize.py: a file called tokenize.py would shadow the stdlib module.)
"""
import argparse
import json
import unicodedata
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from tqdm import tqdm

# Reserved now so the ids never move; the chat ones are only used at SFT time.
SPECIAL_TOKENS = ["<|endoftext|>", "<|pad|>", "<|system|>", "<|user|>", "<|assistant|>"]


def clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return "\n".join(line.strip() for line in text.strip().splitlines() if line.strip())


def train_tokenizer(texts, vocab_size: int) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFKC()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator(texts, trainer=trainer, length=len(texts))
    return tok


def write_bin(tok: Tokenizer, texts, path: Path, eot: int, batch: int = 10_000) -> int:
    total = 0
    with open(path, "wb") as f:
        for i in tqdm(range(0, len(texts), batch), desc=path.name):
            encs = tok.encode_batch(texts[i : i + batch])
            ids = []
            for e in encs:
                ids.extend(e.ids)
                ids.append(eot)
            arr = np.asarray(ids, dtype=np.uint16)
            f.write(arr.tobytes())
            total += len(arr)
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--out", default="data_cache/tinystories")
    args = ap.parse_args()
    assert args.vocab <= 65536, "uint16 storage needs vocab <= 65536"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("roneneldan/TinyStories")
    splits = {}
    for name, hf_name in [("train", "train"), ("val", "validation")]:
        texts = [clean(t) for t in tqdm(ds[hf_name]["text"], desc=f"clean {name}")]
        splits[name] = [t for t in texts if len(t) > 20]
        print(f"{name}: {len(splits[name]):,} docs (dropped {len(texts) - len(splits[name]):,})")

    tok = train_tokenizer(splits["train"], args.vocab)  # train split only
    tok.save(str(out / "tokenizer.json"))
    eot = tok.token_to_id("<|endoftext|>")

    counts = {name: write_bin(tok, texts, out / f"{name}.bin", eot) for name, texts in splits.items()}
    n_chars = sum(len(t) for t in splits["val"])
    meta = {
        "dataset": "roneneldan/TinyStories",
        "vocab_size": tok.get_vocab_size(),
        "special_tokens": {t: tok.token_to_id(t) for t in SPECIAL_TOKENS},
        "tokens": counts,
        "docs": {k: len(v) for k, v in splits.items()},
        "val_chars_per_token": n_chars / counts["val"],
        "dtype": "uint16",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))

    sample = splits["val"][0][:200]
    print("roundtrip ok:", tok.decode(tok.encode(sample).ids) == sample)


if __name__ == "__main__":
    main()
