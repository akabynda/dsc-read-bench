"""Item 78, y-margin."""
import numpy as np
import pytest

from dscgen import ConfigError, PlotFailed, load, make_plot
from dscgen.draw import AxisLimits

from .test_mut_x_margin import blue, box

KEY = "y-margin"


def cfg_with(margin, *more):
    return load().only([KEY, *more]).set(KEY, margin=margin).set("base", style="plain", noise="low")


def drawn_range(s):
    ys = np.concatenate([c.y for c in s.curves])
    return float(np.nanmin(ys)), float(np.nanmax(ys))


def test_limits_are_the_drawn_range_with_the_drawn_margins():
    for seed in range(10):
        s = make_plot(cfg_with([0, 0.7]), seed)
        below, above = s.runs[KEY].values["margin"]
        lo, hi = drawn_range(s)
        assert s.geometry["ylim"] == pytest.approx((lo - below * (hi - lo), hi + above * (hi - lo)))


def gaps(s):
    """The empty bands above and below the line, in shares of the line's height on the picture."""
    _, _, top, bottom = box(s)
    rows = np.flatnonzero(blue(s).any(axis=1))
    rows = rows[(rows >= top - 1) & (rows <= bottom + 1)]
    height = rows[-1] + 1 - rows[0]
    return (bottom - rows[-1] - 1) / height, (rows[0] - top) / height, height


def test_margins_measured_on_the_image():
    for seed in range(8):
        s = make_plot(cfg_with([0, 0.7]), seed)
        below, above = s.runs[KEY].values["margin"]
        under, over, height = gaps(s)
        tol = 3 / height  # the line's width and antialiasing at both ends
        assert under == pytest.approx(below, abs=tol * (1 + below))
        assert over == pytest.approx(above, abs=tol * (1 + above))


def test_on_numbers_growing_down_the_margins_keep_their_sides_on_the_picture():
    cfg = cfg_with([0, 0.7], "y-sign")
    for seed in range(6):
        s = make_plot(cfg, seed)
        below, above = s.runs[KEY].values["margin"]
        assert s.spec.limits["y"].margins == (above, below)  # the numbers' low end is at the top
        under, over, height = gaps(s)
        tol = 3 / height
        assert under == pytest.approx(below, abs=tol * (1 + below))
        assert over == pytest.approx(above, abs=tol * (1 + above))


def test_base_margins_are_matplotlibs():
    for seed in range(4):
        s, b = make_plot(cfg_with([0.05, 0.05]), seed), make_plot(load().set("base", style="plain", noise="low"), seed)
        assert s.geometry["ylim"] == pytest.approx(b.geometry["ylim"], abs=1e-9)


def test_several_curves_share_the_margins():
    cfg = cfg_with([0.2, 0.5], "curve-count").set("curve-count", count=[2, 4])
    for seed in range(6):
        try:
            s = make_plot(cfg, seed)
        except PlotFailed:
            continue
        below, above = s.runs[KEY].values["margin"]
        lo, hi = drawn_range(s)
        assert s.geometry["ylim"] == pytest.approx(AxisLimits((below, above)).resolve(lo, hi))


def test_limits():
    for bad in ([-0.1, 0.2], [0.3, 0.2]):
        with pytest.raises(ConfigError):
            cfg_with(bad)
    s = make_plot(cfg_with([0, 0]), 2)  # no margin: the line touches the top and the bottom of the frame
    under, over, height = gaps(s)
    assert abs(under * height) <= 2 and abs(over * height) <= 2
