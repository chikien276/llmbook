"""Build the V2 pretraining mix: fetch → clean → dedup → tokenizer → tokenize.

  python data/build_mix.py --config configs/data_mix.yaml --out data_cache/fineweb_mix --workers 40
  # smoke test: read a few thousand docs per file straight from the Hub, tiny budgets
  python data/build_mix.py --out data_cache/mix_smoke --remote --max-docs-per-file 3000 --scale 0.001

Every stage writes a completion marker and is skipped on rerun, so an interrupted build continues
where it stopped. To redo a stage, delete its outputs. Layout under --out:
  raw/<repo>/...                         downloaded source files (fetch)
  clean/<source>/<file>.parquet          cleaned text, plus .exact/.bands/.split .npy and .stats.json (clean)
  clean/<source>/<file>.keep.npy         global dedup mask, plus dedup_stats.json (dedup)
  tokenizer.json                         16K byte-level BPE trained on the train split (tokenizer)
  bins/<source>.<split>.bin              per-source uint16 tokens; train.bin, val.bin, test.bin, meta.json (tokenize)
Python 3.10 compatible.
"""
import argparse
import gzip
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mix_clean  # noqa: E402

SPLITS = ("train", "val", "test")
SPECIAL_TOKENS = ["<|endoftext|>", "<|pad|>", "<|system|>", "<|user|>", "<|assistant|>"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- sources & reading

def resolve_files(src: dict) -> list:
    if "discover" in src:
        from huggingface_hub import HfApi
        d = src["discover"]
        names = sorted(f for f in HfApi().list_repo_files(src["repo"], repo_type="dataset") if f.startswith(d["prefix"]))
        return names[: d["take"]]
    return list(src["files"])


def file_stem(name: str) -> str:
    return Path(name).name.split(".")[0]


def open_source(src: dict, name: str, raw_dir: Path, remote: bool):
    """A local path (downloaded, resumable) or, with --remote, a lazily-read file object on the Hub."""
    if remote:
        from huggingface_hub import HfFileSystem
        return HfFileSystem().open(f"datasets/{src['repo']}/{name}", "rb", block_size=8 * 2**20)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(src["repo"], name, repo_type="dataset", local_dir=str(raw_dir / src["repo"]))


def iter_text_batches(handle, name: str, field: str, batch_size: int, max_docs):
    seen = 0
    if name.endswith(".parquet"):
        for rb in pq.ParquetFile(handle).iter_batches(batch_size=batch_size, columns=[field]):
            texts = rb.column(0).to_pylist()
            if max_docs is not None:
                texts = texts[: max_docs - seen]
            seen += len(texts)
            yield texts
            if max_docs is not None and seen >= max_docs:
                return
    elif name.endswith(".json.gz") or name.endswith(".jsonl.gz"):
        f = handle if not isinstance(handle, (str, Path)) else open(handle, "rb")
        batch = []
        with gzip.open(f, "rt", encoding="utf-8") as lines:
            for line in lines:
                batch.append(json.loads(line).get(field))
                seen += 1
                if len(batch) == batch_size or (max_docs is not None and seen >= max_docs):
                    yield batch
                    batch = []
                    if max_docs is not None and seen >= max_docs:
                        return
        if batch:
            yield batch
    else:
        raise ValueError(f"don't know how to read {name}")


def clean_files(out: Path, cfg: dict, sources: list):
    """(source, stem) pairs in config order: the order dedup uses to decide which copy is kept."""
    pairs = []
    for s in sources:
        d = out / "clean" / s
        stems = sorted(p.name[: -len(".stats.json")] for p in d.glob("*.stats.json"))
        pairs += [(s, st) for st in stems]
    return pairs


# ---------------------------------------------------------------- stages

def stage_clean(args, cfg, sources, pool):
    for s in sources:
        src = cfg["sources"][s]
        kind = src.get("kind", "prose")
        for name in resolve_files(src):
            stem = file_stem(name)
            d = out_dir(args) / "clean" / s
            d.mkdir(parents=True, exist_ok=True)
            marker = d / f"{stem}.stats.json"
            if marker.exists():
                log(f"clean {s}/{stem}: done already")
                continue
            log(f"clean {s}/{stem}: reading {src['repo']}/{name}{' (remote)' if args.remote else ''}")
            handle = open_source(src, name, out_dir(args) / "raw", args.remote)
            writer = None
            exact, bands, split = [], [], []
            stats = {"docs_in": 0, "docs_kept": 0, "chars_kept": 0, "rejected": {}}
            t0 = time.time()

            def flush(results):
                nonlocal writer
                for r in results:
                    stats["docs_in"] += r["n_in"]
                    for k, v in r["reasons"].items():
                        stats["rejected"][k] = stats["rejected"].get(k, 0) + v
                    if not r["text"]:
                        continue
                    table = pa.table({"text": pa.array(r["text"], type=pa.large_string())})
                    if writer is None:
                        writer = pq.ParquetWriter(d / f"{stem}.parquet.tmp", table.schema, compression="zstd")
                    writer.write_table(table)
                    exact.append(r["exact"]); bands.append(r["bands"]); split.append(r["split"])
                    stats["docs_kept"] += len(r["text"])
                    stats["chars_kept"] += sum(len(t) for t in r["text"])

            group = []
            for texts in iter_text_batches(handle, name, src["text_field"], 1000, args.max_docs_per_file):
                group.append((texts, kind, cfg["val_fraction"], cfg["test_fraction"]))
                if len(group) >= args.workers * 2:  # bounded: never more than this many batches in flight
                    flush(pool.map(mix_clean.process_batch, group))
                    group = []
                    log(f"  {s}/{stem}: {stats['docs_in']:,} in, {stats['docs_kept']:,} kept, "
                        f"{stats['docs_in'] / (time.time() - t0):,.0f} docs/s")
            if group:
                flush(pool.map(mix_clean.process_batch, group))
            if writer is None:
                raise RuntimeError(f"{s}/{stem}: no documents survived cleaning")
            writer.close()
            os.replace(d / f"{stem}.parquet.tmp", d / f"{stem}.parquet")
            np.save(d / f"{stem}.exact.npy", np.concatenate(exact))
            np.save(d / f"{stem}.bands.npy", np.concatenate(bands))
            np.save(d / f"{stem}.split.npy", np.concatenate(split))
            stats["seconds"] = round(time.time() - t0, 1)
            marker.write_text(json.dumps(stats, indent=2))  # written last = completion marker
            log(f"clean {s}/{stem}: kept {stats['docs_kept']:,}/{stats['docs_in']:,}, rejected {stats['rejected']}")


def stage_dedup(args, cfg, sources):
    out = out_dir(args)
    marker = out / "clean" / "dedup_stats.json"
    if marker.exists():
        log("dedup: done already")
        return
    pairs = clean_files(out, cfg, sources)
    exact = [np.load(out / "clean" / s / f"{st}.exact.npy") for s, st in pairs]
    bands = [np.load(out / "clean" / s / f"{st}.bands.npy") for s, st in pairs]
    sizes = [len(e) for e in exact]
    E = np.concatenate(exact)
    B = np.concatenate(bands)
    n = len(E)
    idx = np.arange(n)

    def dup_of_earlier(keys):
        _, first, inv = np.unique(keys, return_index=True, return_inverse=True)
        return first[inv.reshape(-1)] != idx

    dup_exact = dup_of_earlier(E)
    dup_near = np.zeros(n, dtype=bool)
    for b in range(B.shape[1]):
        dup_near |= dup_of_earlier(B[:, b])
    dup_near &= ~dup_exact
    keep = ~(dup_exact | dup_near)

    stats, off = {}, 0
    for (s, st), k in zip(pairs, sizes):
        np.save(out / "clean" / s / f"{st}.keep.npy", keep[off: off + k])
        st_ = stats.setdefault(s, {"docs": 0, "exact_dups": 0, "near_dups": 0, "kept": 0})
        st_["docs"] += k
        st_["exact_dups"] += int(dup_exact[off: off + k].sum())
        st_["near_dups"] += int(dup_near[off: off + k].sum())
        st_["kept"] += int(keep[off: off + k].sum())
        off += k
    marker.write_text(json.dumps(stats, indent=2))
    log(f"dedup: {n:,} docs, {int(dup_exact.sum()):,} exact dups, {int(dup_near.sum()):,} near dups, {int(keep.sum()):,} kept")
    for s, v in stats.items():
        log(f"  {s}: {v}")


def iter_kept(out: Path, s: str, stem: str, split_id: int, batch_size: int = 2000):
    d = out / "clean" / s
    keep = np.load(d / f"{stem}.keep.npy")
    split = np.load(d / f"{stem}.split.npy")
    want = keep & (split == split_id)
    off = 0
    for rb in pq.ParquetFile(d / f"{stem}.parquet").iter_batches(batch_size=batch_size, columns=["text"]):
        texts = rb.column(0).to_pylist()
        m = want[off: off + len(texts)]
        off += len(texts)
        sel = [t for t, k in zip(texts, m) if k]
        if sel:
            yield sel


def stage_tokenizer(args, cfg, sources):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    out = out_dir(args)
    path = out / "tokenizer.json"
    if path.exists():
        log("tokenizer: done already")
        return
    tc = cfg["tokenizer"]
    total_tokens = sum(cfg["sources"][s]["tokens"] for s in sources)
    budget_chars = int(tc["train_chars"] * args.scale)
    pairs = clean_files(out, cfg, sources)

    def sample():
        for s in sources:
            want = budget_chars * cfg["sources"][s]["tokens"] / total_tokens  # same proportions as the mix
            got = 0
            for src_s, st in pairs:
                if src_s != s:
                    continue
                for texts in iter_kept(out, s, st, split_id=0):
                    for t in texts:
                        yield t
                        got += len(t)
                        if got >= want:
                            break
                    if got >= want:
                        break
                if got >= want:
                    break
            log(f"  tokenizer sample: {s} {got / 1e6:,.1f}M chars")

    tok = Tokenizer(models.BPE())
    pre = [pre_tokenizers.ByteLevel(add_prefix_space=False)]
    if tc.get("split_digits", True):
        pre.insert(0, pre_tokenizers.Digits(individual_digits=True))
    tok.pre_tokenizer = pre_tokenizers.Sequence(pre)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=tc["vocab_size"], special_tokens=SPECIAL_TOKENS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    log(f"tokenizer: training {tc['vocab_size']} BPE on ~{budget_chars / 1e6:,.0f}M chars")
    t0 = time.time()
    tok.train_from_iterator(sample(), trainer=trainer)
    tok.save(str(path.with_suffix(".json.tmp")))
    os.replace(path.with_suffix(".json.tmp"), path)
    log(f"tokenizer: saved {path} ({time.time() - t0:.0f}s)")


def stage_tokenize(args, cfg, sources):
    from tokenizers import Tokenizer

    out = out_dir(args)
    if (out / "meta.json").exists():
        log("tokenize: done already")
        return
    tok = Tokenizer.from_file(str(out / "tokenizer.json"))
    eot = tok.token_to_id("<|endoftext|>")
    assert tok.get_vocab_size() <= 65536
    bins = out / "bins"
    bins.mkdir(parents=True, exist_ok=True)
    pairs = clean_files(out, cfg, sources)
    meta = {"vocab_size": tok.get_vocab_size(), "dtype": "uint16",
            "special_tokens": {t: tok.token_to_id(t) for t in SPECIAL_TOKENS},
            "sources": {}, "tokens": {}}
    for s in sources:
        target = int(cfg["sources"][s]["tokens"] * args.scale)
        budgets = {"train": target, "val": max(1, int(target * cfg["val_fraction"])),
                   "test": max(1, int(target * cfg["test_fraction"]))}
        meta["sources"][s] = {}
        for split_id, split in enumerate(SPLITS):
            done_marker = bins / f"{s}.{split}.done"
            path = bins / f"{s}.{split}.bin"
            if done_marker.exists():
                meta["sources"][s][split] = json.loads(done_marker.read_text())
                continue
            budget, n_tok, n_docs, n_chars = budgets[split], 0, 0, 0
            t0 = time.time()
            with open(path, "wb") as f:
                for src_s, st in pairs:
                    if src_s != s or n_tok >= budget:
                        continue
                    for texts in iter_kept(out, s, st, split_id, batch_size=4096):
                        encs = tok.encode_batch(texts)
                        chunk = []
                        for t, e in zip(texts, encs):
                            ids = e.ids + [eot]
                            room = budget - n_tok
                            if len(ids) > room:  # last document: keep only the part that fits
                                chunk.append(ids[:room])
                                n_chars += int(len(t) * room / len(ids))
                                n_tok += room
                                n_docs += 1
                                break
                            chunk.append(ids)
                            n_tok += len(ids)
                            n_chars += len(t)
                            n_docs += 1
                        f.write(np.fromiter((i for ids in chunk for i in ids), dtype=np.uint16).tobytes())
                        if n_tok >= budget:
                            break
            info = {"tokens": n_tok, "budget": budget, "docs": n_docs,
                    "chars_per_token": round(n_chars / max(1, n_tok), 3), "short": n_tok < budget}
            done_marker.write_text(json.dumps(info))
            meta["sources"][s][split] = info
            log(f"tokenize {s}.{split}: {n_tok:,}/{budget:,} tokens, {n_docs:,} docs, "
                f"{info['chars_per_token']} chars/token{'  ** SHORT of budget **' if info['short'] else ''} "
                f"({time.time() - t0:.0f}s)")
    for split in SPLITS:  # concatenate; the trainer samples random windows, so order doesn't matter
        total = 0
        with open(out / f"{split}.bin.tmp", "wb") as f:
            for s in sources:
                with open(bins / f"{s}.{split}.bin", "rb") as g:
                    while chunk := g.read(64 * 2**20):
                        f.write(chunk)
                        total += len(chunk) // 2
        os.replace(out / f"{split}.bin.tmp", out / f"{split}.bin")
        meta["tokens"][split] = total
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    log(f"tokenize: train {meta['tokens']['train']:,}, val {meta['tokens']['val']:,}, test {meta['tokens']['test']:,} tokens")


# ---------------------------------------------------------------- main

def out_dir(args) -> Path:
    return Path(args.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data_mix.yaml")
    ap.add_argument("--out", default="data_cache/fineweb_mix")
    ap.add_argument("--stage", default="clean,dedup,tokenizer,tokenize",
                    help="comma list of: clean (includes fetch), dedup, tokenizer, tokenize")
    ap.add_argument("--sources", default=None, help="comma list; default all in config order")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--remote", action="store_true", help="read files directly from the Hub instead of downloading")
    ap.add_argument("--max-docs-per-file", type=int, default=None, help="smoke tests: stop each file after N docs")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply token budgets and tokenizer sample size")
    args = ap.parse_args()

    os.environ.setdefault("RAYON_NUM_THREADS", str(args.workers))  # tokenizers' thread pool
    cfg = yaml.safe_load(Path(args.config).read_text())
    sources = args.sources.split(",") if args.sources else list(cfg["sources"])
    stages = args.stage.split(",")
    out_dir(args).mkdir(parents=True, exist_ok=True)
    log(f"build_mix: stages {stages}, sources {sources}, workers {args.workers}, out {args.out}")
    t0 = time.time()
    if "clean" in stages:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            stage_clean(args, cfg, sources, pool)
    if "dedup" in stages:
        stage_dedup(args, cfg, sources)
    if "tokenizer" in stages:
        stage_tokenizer(args, cfg, sources)
    if "tokenize" in stages:
        stage_tokenize(args, cfg, sources)
    log(f"build_mix: finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
