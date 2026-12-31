from pathlib import Path
from runpy import run_path

import pytest

lesson = run_path(str(Path(__file__).with_name("lesson.py")))


def test_vectors():
    dot, cosine = lesson["dot"], lesson["cosine"]
    a, b = [3, 4], [6, 8]
    assert (dot(a, a), dot(b, b), dot(a, b)) == (25, 100, 50)
    assert cosine(a, b) == 1
    assert cosine(a, [-4, 3]) == 0
    assert cosine(a, [-6, -8]) == -1
    with pytest.raises(ValueError):
        dot(a, [1])


def test_projection():
    import torch
    x = [[3, 4, 0], [1, 2, 1]]
    w = [[1, 0, 2], [0, 1, -1], [1, 1, 1], [2, 0, 0]]
    result = lesson["project"](x, w)
    assert result == [[3, 4, 7, 6], [3, 1, 4, 2]]
    assert result == (torch.tensor(x) @ torch.tensor(w).T).tolist()


def test_layout():
    import torch
    x, heads, wrong, merged = lesson["layouts"]()
    assert heads.shape == wrong.shape == (2, 4, 3, 5)
    assert heads.stride() == (60, 5, 20, 1)
    assert heads[0, 1, 0].tolist() == list(range(5, 10))
    assert wrong[0, 1, 0].tolist() == list(range(15, 20))
    assert not heads.is_contiguous()
    assert torch.equal(x, merged)
    with pytest.raises(RuntimeError):
        heads.contiguous().transpose(1, 2).view(2, 3, 20)
    a, b = lesson["offsets"]()
    assert a.shape == b.shape == (2, 3, 5)
    assert (a[1, 1, 4], b[1, 1, 4]) == (9, 5)
    assert torch.zeros(2, 3, 256).view(2, 3, 4, 64).shape == (2, 3, 4, 64)
    assert (torch.zeros(2, 3, 256) @ torch.zeros(256, 8192)).shape == (2, 3, 8192)
