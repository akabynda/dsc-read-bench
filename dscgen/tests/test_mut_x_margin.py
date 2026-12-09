"""Item 77, x-margin."""
import io

import numpy as np
import pytest
from PIL import Image

from dscgen import ConfigError, PlotFailed, load, make_plot

KEY = "x-margin"


def cfg_with(margin, *more):
    return load().only([KEY, *more]).set(KEY, margin=margin).set("base", style="plain", noise="low")


def blue(s):
    """Pixels of the plain style's blue line."""
    a = np.asarray(Image.open(io.BytesIO(s.output)).convert("RGB"), float)
    return (a[..., 2] - a[..., 0] > 60) & (a[..., 2] > 120)


def box(s):
    pts = dict(zip(s.points["names"], s.image.xy))
    return pts[("box_tl",)][0], pts[("box_tr",)][0], pts[("box_tl",)][1], pts[("box_bl",)][1]


def test_limits_are_the_window_with_the_drawn_margins():
    for seed in range(10):
        s = make_plot(cfg_with([0, 0.3]), seed)
        left, right = s.runs[KEY].values["margin"]
        assert 0 <= left <= 0.3 and 0 <= right <= 0.3
        w, x = s.window, s.units.x
        want = (x(w.start) - left * w.width, x(w.start + w.width) + right * w.width)
        assert s.geometry["xlim"] == pytest.approx(want)


def test_margins_measured_on_the_image():
    """The empty bands between the frame and the line's ends, as shares of the window's width on the picture."""
    for seed in range(8):
        s = make_plot(cfg_with([0, 0.3]), seed)
        left, right = s.runs[KEY].values["margin"]
        x0, x1, _, _ = box(s)
        cols = np.flatnonzero(blue(s).any(axis=0))
        per_window = (x1 - x0) / (1 + left + right)  # pixels of the window's width
        lw = 2  # half the line's width and its antialiasing, pixels
        assert (cols[0] - x0) / per_window == pytest.approx(left, abs=lw / per_window), seed
        assert (x1 - cols[-1] - 1) / per_window == pytest.approx(right, abs=lw / per_window), seed


def test_base_margins_are_matplotlibs():
    for seed in range(4):
        s, b = make_plot(cfg_with([0.05, 0.05]), seed), make_plot(load().set("base", style="plain", noise="low"), seed)
        assert s.geometry["xlim"] == pytest.approx(b.geometry["xlim"], abs=1e-9)


def test_curves_ending_inside_keep_the_margins_from_the_window_edges():
    cfg = cfg_with([0.1, 0.2], "curve-left-end").set("curve-left-end", shift=[0.5, 1])
    for seed in range(6):
        s = make_plot(cfg, seed)
        left, right = s.runs[KEY].values["margin"]
        w, x = s.window, s.units.x
        want = (x(w.start) - left * w.width, x(w.start + w.width) + right * w.width)
        assert s.geometry["xlim"] == pytest.approx(want)
        c = s.curves[0]
        assert c.T[0] > w.start or c.T[-1] < w.start + w.width


def test_an_axis_below_absolute_zero_fails_the_plot():
    """Margins of 3 windows: the axis starts 300 K left of the window, below 0 K for windows starting under 26.85 °C."""
    failed = made = 0
    for seed in range(40):
        b = make_plot(load(), seed)
        low = b.units.x(b.window.start) - 3 * b.window.width
        try:
            s = make_plot(cfg_with([3, 3]), seed)
        except PlotFailed as e:
            assert low < b.units.x(-273.15) and "below 0 K" in str(e), seed
            failed += 1
            continue
        assert low >= b.units.x(-273.15) and min(s.geometry["xlim"]) == pytest.approx(low), seed
        made += 1
    assert failed >= 3 and made >= 3


def test_warns_when_a_margin_can_reach_below_absolute_zero():
    assert "WARNING" not in load().only([KEY]).check()  # the protocol's margins
    assert "temperature axis may start" in load().only([KEY]).set(KEY, margin=[0, 3]).check()  # from 0 °C, 300 K out
    wide = load().only([KEY, "range-width"]).set("range-width", width=[30, 400])  # windows from -180 °C
    assert "temperature axis may start" in wide.check()  # its own warning: range-width warns of none here
    assert "WARNING" not in load().only([KEY, "range-place"]).set("range-place", middle=[100, 200]).check()


def test_limits():
    for bad in ([-0.1, 0.2], [0.3, 0.2]):
        with pytest.raises(ConfigError):
            cfg_with(bad)
    s = make_plot(cfg_with([0, 0]), 2)  # no margin: the line runs from frame to frame
    x0, x1, _, _ = box(s)
    cols = np.flatnonzero(blue(s).any(axis=0))
    assert abs(cols[0] - x0) <= 2 and abs(cols[-1] + 1 - x1) <= 2
