"""Per-document cleaning, filtering, hashing and MinHash for the pretraining mix.

Pure functions, so worker processes can run them and tests can check them. Python 3.10 compatible,
because the Dell runs the system Python.
"""
import re
import unicodedata

import numpy as np
import xxhash

# ---------- normalization ----------

_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_TRAIL_WS = re.compile(r"[ \t]+\n")
_MANY_NL = re.compile(r"\n{3,}")
_INLINE_WS = re.compile(r"[ \t\u00a0]{2,}")
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_IPV4 = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")


def normalize(text: str, kind: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CTRL.sub("", text)
    if kind != "code":
        # NFKC folds compatibility forms (full-width letters, ligatures, non-breaking spaces).
        # Code is left alone: NFKC can change string literals and identifiers.
        text = unicodedata.normalize("NFKC", text)
        text = _INLINE_WS.sub(" ", text)
    text = _TRAIL_WS.sub("\n", text + "\n")
    text = _MANY_NL.sub("\n\n", text)
    return text.strip("\n") if kind == "code" else text.strip()


def scrub_pii(text: str) -> str:
    """Replace email addresses and IPv4 addresses with placeholders. Phone numbers are not handled:
    any regex for them also hits years, prices and math."""
    text = _EMAIL.sub("[email]", text)
    return _IPV4.sub("[ip]", text)


# ---------- quality filters ----------

LIMITS = {
    #          min_chars  max_chars  min_alpha  max_dup_lines
    "prose":   (200,      200_000,   0.60,      0.30),
    "math":    (200,      200_000,   0.40,      0.30),
    "stories": (100,      50_000,    0.60,      0.30),
    "code":    (100,      100_000,   0.00,      1.01),   # alpha / dup-line checks off for code
}


def reject_reason(text: str, kind: str):
    """None if the document is kept, else a short reason string (used for the stats)."""
    min_c, max_c, min_alpha, max_dup = LIMITS[kind]
    n = len(text)
    if n < min_c:
        return "too_short"
    if n > max_c:
        return "too_long"
    if text.count("\ufffd") > n * 0.001:
        return "bad_unicode"
    if min_alpha > 0:
        nonspace = sum(1 for c in text if not c.isspace())
        alpha = sum(1 for c in text if c.isalpha())
        if nonspace == 0 or alpha / nonspace < min_alpha:
            return "low_alpha"
    if max_dup <= 1.0:
        lines = [l for l in text.split("\n") if l.strip()]
        if len(lines) >= 5 and 1 - len(set(lines)) / len(lines) > max_dup:
            return "dup_lines"
    return None


# ---------- hashing ----------

_WS = re.compile(r"\s+")


def exact_hash(text: str) -> int:
    """Hash of the lowercased, whitespace-collapsed text: catches copies that differ only in spacing."""
    return xxhash.xxh64_intdigest(_WS.sub(" ", text.lower()).strip().encode("utf-8"))


def assign_split(h: int, val_fraction: float, test_fraction: float) -> int:
    """0 = train, 1 = val, 2 = test. A function of the content hash, so it's stable across rebuilds
    and exact duplicates always land in the same split."""
    r = (h >> 11) % 1_000_000 / 1_000_000
    if r < val_fraction:
        return 1
    if r < val_fraction + test_fraction:
        return 2
    return 0


N_BANDS, ROWS = 16, 8            # 128 permutations; LSH threshold ~ (1/16)^(1/8) ≈ 0.71 Jaccard
_rng = np.random.default_rng(1234)
_A = (_rng.integers(1, 2**63, N_BANDS * ROWS, dtype=np.uint64) * 2 + 1).astype(np.uint64)  # odd
_B = _rng.integers(0, 2**63, N_BANDS * ROWS, dtype=np.uint64)
_BAND_MIX = (_rng.integers(1, 2**63, ROWS, dtype=np.uint64) * 2 + 1).astype(np.uint64)
_WORD = re.compile(r"\w+")
SHINGLE = 5
MAX_WORDS = 3000


def minhash_bands(text: str) -> np.ndarray:
    """16 LSH band keys (uint64). Two documents with Jaccard similarity ≳ 0.7 over word 5-grams very
    likely share at least one key.

    Shingle hashes come from xxh64 (stable across processes, unlike Python's hash()). Permutations
    use multiply-shift hashing on uint64, where wrapping overflow is the intended behavior.
    """
    words = _WORD.findall(text.lower())[:MAX_WORDS]
    if len(words) < SHINGLE:
        # Too short to shingle: give unique keys so this doc only dedups through exact_hash.
        return np.full(N_BANDS, exact_hash(text), dtype=np.uint64) ^ np.arange(1, N_BANDS + 1, dtype=np.uint64) << np.uint64(56)
    sh = np.fromiter(
        (xxhash.xxh64_intdigest(" ".join(words[i:i + SHINGLE]).encode("utf-8")) for i in range(len(words) - SHINGLE + 1)),
        dtype=np.uint64,
    )
    with np.errstate(over="ignore"):
        perm = (sh[:, None] * _A[None, :] + _B[None, :]) >> np.uint64(32)   # (n_shingles, 128)
        sig = perm.min(axis=0).reshape(N_BANDS, ROWS)
        keys = (sig * _BAND_MIX[None, :]).sum(axis=1)                      # wraps mod 2^64
    return keys + np.arange(N_BANDS, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)  # bands never collide with each other


# ---------- batch entry point (runs in worker processes) ----------

def process_batch(args):
    texts, kind, val_fraction, test_fraction = args
    kept, exact, bands, split = [], [], [], []
    reasons = {}
    for t in texts:
        if not isinstance(t, str):
            reasons["not_text"] = reasons.get("not_text", 0) + 1
            continue
        t = scrub_pii(normalize(t, kind))
        r = reject_reason(t, kind)
        if r:
            reasons[r] = reasons.get(r, 0) + 1
            continue
        h = exact_hash(t)
        kept.append(t)
        exact.append(h)
        bands.append(minhash_bands(t))
        split.append(assign_split(h, val_fraction, test_fraction))
    return {
        "text": kept,
        "exact": np.array(exact, dtype=np.uint64),
        "bands": np.stack(bands) if bands else np.zeros((0, N_BANDS), dtype=np.uint64),
        "split": np.array(split, dtype=np.uint8),
        "reasons": reasons,
        "n_in": len(texts),
    }
