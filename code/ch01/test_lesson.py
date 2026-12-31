from pathlib import Path
from runpy import run_path

import pytest

lesson = run_path(str(Path(__file__).with_name("lesson.py")))


def test_read():
    import torch
    total, product, loss, scores, weights, mix, m, v, updated = lesson["read"]()
    assert (total, product) == (9, 24)
    assert loss == pytest.approx(0.28768207)
    assert scores == [0, 1]
    assert weights == pytest.approx([0.26894142, 0.73105858])
    assert mix == pytest.approx(4.9242343)
    assert (m, v, updated) == pytest.approx((0.4, 0.016, 1.898))
    w = torch.tensor(2., requires_grad=True)
    (w**2).backward()
    assert w.grad.item() == 4
    torch.optim.AdamW([w], lr=0.1).step()
    assert w.item() == pytest.approx(updated)
    assert 2 - 0.1 * 4 == pytest.approx(1.6)
    assert 0.5 == 1/2 and int("4,096".replace(",", "")) == 4096
    assert sum([2, 3, 4][1:]) == 7
