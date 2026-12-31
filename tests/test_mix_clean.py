import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import mix_clean as mc  # noqa: E402

random.seed(0)
_r = random.Random(0)
VOCAB = ["".join(_r.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(_r.randint(3, 9))) for _ in range(5000)]


def doc(n=400, seed=0):
    r = random.Random(seed)
    return " ".join(r.choice(VOCAB) for _ in range(n))


def test_normalize_prose_and_code():
    assert mc.normalize("Ｈｅｌｌｏ\u00a0\u00a0world  \r\n\r\n\r\n\r\nnext\x07", "prose") == "Hello world\n\nnext"
    code = "def f():\r\n    return  'ｘ'   \n\n\n\n\nx = 1"
    assert mc.normalize(code, "code") == "def f():\n    return  'ｘ'\n\nx = 1"  # indentation + literal kept


def test_scrub_pii():
    s = mc.scrub_pii("mail bob.smith@example.co.uk or ping 192.168.1.20, version 3.14.15 stays")
    assert s == "mail [email] or ping [ip], version 3.14.15 stays"


def test_reject_reasons():
    assert mc.reject_reason("short", "prose") == "too_short"
    assert mc.reject_reason("1234 5678 " * 50, "prose") == "low_alpha"
    assert mc.reject_reason("\n".join(["same line here"] * 20), "prose") == "dup_lines"
    assert mc.reject_reason(doc(), "prose") is None
    assert mc.reject_reason("x = [1, 2, 3]\n" * 20, "code") is None  # code skips alpha/dup checks


def test_exact_hash_ignores_case_and_spacing():
    assert mc.exact_hash("Hello   World\n") == mc.exact_hash("hello world")
    assert mc.exact_hash("hello world") != mc.exact_hash("hello world!")


def test_split_is_stable_and_proportional():
    hs = [mc.exact_hash(doc(20, s)) for s in range(20000)]
    splits = np.array([mc.assign_split(h, 0.05, 0.05) for h in hs])
    assert abs((splits == 1).mean() - 0.05) < 0.01 and abs((splits == 2).mean() - 0.05) < 0.01
    assert [mc.assign_split(h, 0.05, 0.05) for h in hs[:100]] == list(splits[:100])


def shares_band(a, b):
    return bool((mc.minhash_bands(a) == mc.minhash_bands(b)).any())


def test_minhash_catches_near_duplicates():
    base = doc(600, 1).split()
    edited = base.copy()
    for i in range(0, 600, 60):  # change ~2% of words: Jaccard over 5-grams stays ~0.9
        edited[i] = "CHANGED"
    assert shares_band(" ".join(base), " ".join(edited))


def test_minhash_separates_different_docs():
    hits = sum(shares_band(doc(400, s), doc(400, s + 1000)) for s in range(50))
    assert hits == 0


def test_minhash_short_docs_get_unique_keys():
    a, b = mc.minhash_bands("one two"), mc.minhash_bands("three four")
    assert not (a == b).any()


def test_process_batch():
    texts = [doc(300, 1), "tiny", None, doc(300, 2)]
    r = mc.process_batch((texts, "prose", 0.0, 0.0))
    assert r["n_in"] == 4 and len(r["text"]) == 2
    assert r["reasons"] == {"too_short": 1, "not_text": 1}
    assert r["bands"].shape == (2, mc.N_BANDS) and r["bands"].dtype == np.uint64
    assert (r["split"] == 0).all()
