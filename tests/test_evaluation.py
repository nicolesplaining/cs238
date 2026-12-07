import pytest
from grid_ast.evaluate import wilson


def test_wilson_nonzero_upper_bound_for_no_failures():
    lo, hi = wilson(0, 200)
    assert lo == pytest.approx(0, abs=1e-15)
    assert hi == pytest.approx(.018845326, abs=1e-8)
    assert wilson(200, 200)[1] == pytest.approx(1)
