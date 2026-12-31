import torch
import torch.nn.functional as F
from torch import nn


class SwiGLU(nn.Module):
    """FFN(x) = W2( silu(W1 x) * W3 x ).

    The gate (W1) decides per hidden unit how much of the value path (W3) passes through. Three
    matrices instead of two, so the hidden width is usually ~8/3 * dim to keep the parameter count
    of a 4*dim GELU MLP.
    """

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)  # gate
        self.w3 = nn.Linear(dim, hidden, bias=False)  # value
        self.w2 = nn.Linear(hidden, dim, bias=False)  # down projection

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))
