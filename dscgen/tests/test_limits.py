"""Axis limits and margins as data: matplotlib's margins by default, set by mutators as shares or values."""
import numpy as np
import pytest

from dscgen import make_plot
from dscgen.draw import AxisLimits

from .helpers import with_test_mutators


def data_extent(scene, axis):
    vals = np.concatenate([getattr(c, axis) for c in scene.curves])
    return float(np.nanmin(vals)), float(np.nanmax(vals))


def test_default_limits_are_matplotlibs():
    with with_test_mutators() as cfg:
        for seed in range(6):
            s = make_plot(cfg, seed)
            assert all(lim.is_default() for lim in s.spec.limits.values())
            for axis, key in (("x", "xlim"), ("y", "ylim")):  # resolve() gives what matplotlib's autoscale gave
                assert np.allclose(AxisLimits().resolve(*data_extent(s, axis)), s.geometry[key], rtol=0, atol=1e-9)


def test_margins_limits_and_cuts_set_by_a_mutator(tmp_path):
    with with_test_mutators() as cfg:
        for seed in range(4):
            s = make_plot(cfg.only(["test-limits"]), seed)
            x0, x1 = data_extent(s, "x")
            y0, y1 = data_extent(s, "y")
            assert s.geometry["xlim"] == pytest.approx((x0, x1 + 0.2 * (x1 - x0)))
            assert s.geometry["ylim"] == pytest.approx((y0 - 0.1 * (y1 - y0), s.info["middle"]))
        from dscgen.labels import record
        assert record(s, "x.png")["limits"]["y"] == {"margins": [0.1, 0.0], "limits": [None, s.info["middle"]],
                                                     "cut": ["high"], "inverted": False}
