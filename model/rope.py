"""Rotary position embeddings (RoPE).

Each pair of dimensions (i, i + head_dim/2) in q and k is rotated by angle pos * theta^(-2i/head_dim).
Rotating q by pos_q and k by pos_k makes q·k depend only on (pos_q - pos_k): relative position,
with nothing added to the residual stream. This uses the "split halves" layout (as in HF LLaMA),
not interleaved pairs; the two are equivalent up to a fixed permutation of q/k dims.
"""
import torch


def precompute_rope(head_dim: int, max_seq_len: int, theta: float = 10000.0, device=None):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    pos = torch.arange(max_seq_len, device=device).float()
    angles = torch.outer(pos, inv_freq)          # (T, head_dim/2)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, H, T, head_dim); cos/sin: (T, head_dim/2), already sliced to the right positions."""
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d].float(), x[..., d:].float()
    cos, sin = cos[None, None], sin[None, None]
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.type_as(x)
