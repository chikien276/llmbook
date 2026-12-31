from pathlib import Path
from runpy import run_path

import pytest

lesson = run_path(str(Path(__file__).with_name("lesson.py")))


def test_information():
    from math import log, exp
    p, likelihood, entropy, loss, perplexity = lesson["example"]()
    assert p == pytest.approx([2/3, 1/3])
    assert likelihood == pytest.approx(8/81)
    assert entropy == pytest.approx(0.56233514)
    assert loss == pytest.approx(0.57875190)
    assert perplexity == pytest.approx(1.78381067)
    assert -log(likelihood)/4 == pytest.approx(loss)
    assert (-log(p[0]), -log(p[1])) == pytest.approx((0.4054651, 1.0986123))
    assert (log(4096), log(8192)) == pytest.approx((8.317766, 9.010913))
    assert exp(log(4096)) == pytest.approx(4096)
    assert lesson["cross_entropy"]([0.75, 0.25], [0.5, 0.5]) == pytest.approx(log(2))
    assert (log(1.5)+log(3))/2 == pytest.approx(0.7520387)


def test_mask_and_weighting():
    import torch
    from math import log
    scores = [log(2), 0]
    batches = [[(scores, 0)]*3, [(scores, 1), (scores, -100)]]
    value = lesson["evaluate"](batches)
    expected = torch.nn.functional.cross_entropy(
        torch.tensor([scores]*5), torch.tensor([0, 0, 0, 1, -100]))
    assert value == pytest.approx(expected.item())
    assert value == pytest.approx(lesson["example"]()[3])
    with pytest.raises(ValueError):
        lesson["evaluate"]([[(scores, -100)]])


def test_extreme_scores():
    assert lesson["softmax"]([1000, 1000]) == [0.5, 0.5]
    assert lesson["evaluate"]([[([0, -1000], 1)]]) == 1000
    assert lesson["softmax"]([1000, 999]) == pytest.approx(lesson["softmax"]([1, 0]))
