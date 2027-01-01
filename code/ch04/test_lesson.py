from math import log
from pathlib import Path
from runpy import run_path

import pytest

lesson = run_path(str(Path(__file__).with_name("lesson.py")))
Value = lesson["Value"]


def test_branching_graph():
    assert lesson["example"]() == pytest.approx((1, 8, 1.6, 0.36))
    assert lesson["finite_difference"](lesson["square_loss"], 2) == pytest.approx(8)
    w = Value(2)
    shared = w * w
    loss = shared + shared
    loss.backward()
    assert w.grad == 8
    # The scratch engine resets the graph, not just the leaves.
    loss.backward()
    assert w.grad == 8


def test_logit_gradients():
    scores = [log(2), 0, 0]
    cost, grads = lesson["logit_example"]()
    assert cost == pytest.approx(log(4))
    assert grads == pytest.approx([0.5, -0.75, 0.25])
    assert sum(grads) == pytest.approx(0)
    assert grads == pytest.approx(lesson["softmax_gradient"](scores, 1))
    for i in range(len(scores)):
        def loss_at(z):
            values = [Value(z if j == i else s) for j, s in enumerate(scores)]
            return lesson["cross_entropy"](values, 1).data

        assert lesson["finite_difference"](loss_at, scores[i]) == pytest.approx(grads[i])


def test_extreme_logits():
    scores = [Value(1000), Value(-1000), Value(1000)]
    loss = lesson["cross_entropy"](scores, 1)
    loss.backward()
    assert loss.data == pytest.approx(2000 + log(2))
    assert [s.grad for s in scores] == pytest.approx([0.5, -1, 0.5])


def test_pytorch_agrees_and_accumulates():
    import torch
    import torch.nn.functional as F

    scores = torch.tensor([[log(2), 0, 0], [0, 0, 0]], dtype=torch.float64,
                          requires_grad=True)
    targets = torch.tensor([1, -100])
    loss = F.cross_entropy(scores, targets, ignore_index=-100)
    loss.backward()
    expected = torch.tensor([[0.5, -0.75, 0.25], [0, 0, 0]], dtype=torch.float64)
    torch.testing.assert_close(scores.grad, expected)
    F.cross_entropy(scores, targets, ignore_index=-100).backward()
    torch.testing.assert_close(scores.grad, 2 * expected)
    scores.grad = None
    F.cross_entropy(scores, targets, ignore_index=-100).backward()
    torch.testing.assert_close(scores.grad, expected)


def test_linear_head_gradient():
    import torch
    import torch.nn.functional as F

    x = torch.tensor([2., -3.], dtype=torch.float64, requires_grad=True)
    w = torch.tensor([[log(2)/2, 0], [0, 0], [0, 0]],
                     dtype=torch.float64, requires_grad=True)
    loss = F.cross_entropy((w @ x).unsqueeze(0), torch.tensor([1]))
    loss.backward()
    g = torch.tensor([0.5, -0.75, 0.25], dtype=torch.float64)
    torch.testing.assert_close(w.grad, g[:, None] * x.detach()[None, :])
    torch.testing.assert_close(x.grad, w.detach().T @ g)
