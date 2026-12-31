"""Model correctness tests. CPU-only and tiny, so they run in seconds and don't need the GPU."""
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from model import ModelConfig, Transformer
from model.attention import CausalSelfAttention
from model.rmsnorm import RMSNorm
from model.rope import apply_rope, precompute_rope

ROOT = Path(__file__).resolve().parents[1]


def tiny(**kw) -> ModelConfig:
    base = dict(vocab_size=512, dim=64, n_layers=2, n_heads=4, ffn_hidden=160, max_seq_len=64)
    base.update(kw)
    return ModelConfig(**base)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def test_logits_shape():
    m = Transformer(tiny())
    idx = torch.randint(0, 512, (3, 17))
    logits, loss = m(idx)
    assert logits.shape == (3, 17, 512)
    assert loss is None


def test_initial_loss_is_uniform():
    """At init the logits are tiny, so the model is ~uniform over the vocab: loss ≈ ln(V).

    Targets must be independent of the inputs: with tied embeddings, target == input token gets a
    slightly higher logit (the final hidden state still resembles the input embedding).
    """
    m = Transformer(tiny())
    idx = torch.randint(0, 512, (8, 64))
    tgt = torch.randint(0, 512, (8, 64))
    _, loss = m(idx, tgt)
    assert abs(loss.item() - math.log(512)) < 0.1, loss.item()


@pytest.mark.parametrize("n_kv_heads", [4, 2, 1])
def test_causality(n_kv_heads):
    """Changing token t must not change logits at positions < t."""
    m = Transformer(tiny(n_kv_heads=n_kv_heads)).eval()
    idx = torch.randint(0, 512, (2, 32))
    t = 20
    idx2 = idx.clone()
    idx2[:, t] = (idx2[:, t] + 1) % 512
    a, _ = m(idx)
    b, _ = m(idx2)
    torch.testing.assert_close(a[:, :t], b[:, :t])
    assert not torch.allclose(a[:, t:], b[:, t:])


@pytest.mark.parametrize("n_kv_heads", [4, 2])
def test_attention_matches_naive(n_kv_heads):
    """SDPA (with GQA) matches an explicit masked-softmax implementation."""
    cfg = tiny(n_kv_heads=n_kv_heads)
    attn = CausalSelfAttention(cfg).eval()
    B, T, H, Hkv, hd = 2, 16, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
    x = torch.randn(B, T, cfg.dim)
    cos, sin = precompute_rope(hd, T)
    out = attn(x, cos, sin)

    q = apply_rope(attn.wq(x).view(B, T, H, hd).transpose(1, 2), cos, sin)
    k = apply_rope(attn.wk(x).view(B, T, Hkv, hd).transpose(1, 2), cos, sin)
    v = attn.wv(x).view(B, T, Hkv, hd).transpose(1, 2)
    k = k.repeat_interleave(H // Hkv, dim=1)  # query head h uses kv head h // (H/Hkv)
    v = v.repeat_interleave(H // Hkv, dim=1)
    scores = q @ k.transpose(-1, -2) / math.sqrt(hd)
    scores = scores.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float("-inf"))
    y = (F.softmax(scores, -1) @ v).transpose(1, 2).reshape(B, T, H * hd)
    torch.testing.assert_close(out, attn.wo(y), atol=1e-5, rtol=1e-5)


def test_rope_is_relative():
    """q·k after RoPE depends only on the position difference."""
    hd = 32
    cos, sin = precompute_rope(hd, 128)
    q = torch.randn(1, 1, 1, hd)
    k = torch.randn(1, 1, 1, hd)

    def score(pq, pk):
        qr = apply_rope(q, cos[pq:pq + 1], sin[pq:pq + 1])
        kr = apply_rope(k, cos[pk:pk + 1], sin[pk:pk + 1])
        return (qr * kr).sum().item()

    assert score(10, 3) == pytest.approx(score(107, 100), abs=1e-4)
    assert score(5, 5) == pytest.approx((q * k).sum().item(), abs=1e-5)  # zero offset = no rotation
    assert score(10, 3) != pytest.approx(score(10, 4), abs=1e-3)


def test_rope_preserves_norm():
    cos, sin = precompute_rope(16, 50)
    x = torch.randn(2, 3, 50, 16)
    torch.testing.assert_close(apply_rope(x, cos, sin).norm(dim=-1), x.norm(dim=-1))


def test_rmsnorm_unit_rms():
    n = RMSNorm(64)
    y = n(torch.randn(4, 10, 64) * 7 + 3)
    torch.testing.assert_close(y.pow(2).mean(-1), torch.ones(4, 10), atol=1e-3, rtol=1e-3)


def test_all_params_get_finite_grads():
    m = Transformer(tiny(n_kv_heads=2))
    idx = torch.randint(0, 512, (2, 32))
    _, loss = m(idx[:, :-1], idx[:, 1:])
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name


def test_tied_embeddings():
    m = Transformer(tiny())
    assert m.lm_head.weight is m.tok_emb.weight
    untied = Transformer(tiny(tie_embeddings=False))
    assert untied.num_params() == m.num_params() + 512 * 64


def test_ignore_index():
    m = Transformer(tiny())
    idx = torch.randint(0, 512, (2, 16))
    tgt = idx.clone()
    tgt[:, :8] = -100
    _, masked = m(idx, tgt)
    assert torch.isfinite(masked)
    # masked loss only averages over the 8 unmasked positions
    logits, _ = m(idx)
    expect = F.cross_entropy(logits[:, 8:].reshape(-1, 512), idx[:, 8:].reshape(-1))
    torch.testing.assert_close(masked, expect)


@pytest.mark.parametrize("name,expected_m", [("model_5m", 5.3), ("model_20m", 20.9), ("model_100m", 97.5)])
def test_config_param_counts(name, expected_m):
    cfg = ModelConfig.from_yaml(ROOT / "configs" / f"{name}.yaml")
    with torch.device("meta"):
        m = Transformer(cfg)
    assert m.num_params() / 1e6 == pytest.approx(expected_m, abs=0.1)


def test_generate_runs():
    m = Transformer(tiny()).eval()
    out = m.generate(torch.zeros(1, 1, dtype=torch.long), max_new_tokens=10, top_k=20)
    assert out.shape == (1, 11)
    greedy1 = m.generate(torch.zeros(1, 1, dtype=torch.long), 5, temperature=0)
    greedy2 = m.generate(torch.zeros(1, 1, dtype=torch.long), 5, temperature=0)
    assert torch.equal(greedy1, greedy2)
