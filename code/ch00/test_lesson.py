from pathlib import Path
from runpy import run_path

import pytest

lesson = run_path(str(Path(__file__).with_name("lesson.py")))


def test_update():
    p, w, q, old, new = lesson["learn"]()
    assert p == [0.5, 0.5]
    assert w == [[-0.5, 0], [0.5, 0]]
    assert q == pytest.approx([0.26894142, 0.73105858])
    assert (old, new) == pytest.approx((0.69314718, 0.31326169))
    assert lesson["predict"]((0, 1), w) == p
    assert lesson["learn"]("rain rain")[2] == pytest.approx(q[::-1])
    assert lesson["learn"](rate=0)[2] == p
