"""Item 109, zoom-panel."""
import io

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image

from dscgen import MUTATORS, ConfigError, load, make_plot
from dscgen.labels import columns, rows
from dscgen.mutator import Mutator

from .helpers import ink, with_test_mutators
from .test_points import check_scene

KEY = "zoom-panel"
KEPT = ("seed", "curve", "branch", "event_number", "n_events", "event", "direction", "onset_C", "peak_C", "dH", "tg_C",
        "event_y", "mass_mg", "color", "label", "noise_sigma", "axis", "panel", "xlim0", "xlim1", "ylim0", "ylim1",
        "onset_covered", "peak_covered", "tg_covered", "peak_inside_box", "tg_inside_box")


def cfg_with(more=(), **values):
    values = {"side": ["right", "bottom"], "length": [2, 5], **values}
    return load().only([KEY, *more]).set(KEY, **values)


def test_a_second_plot_beside_without_rows():
    cols = columns(MUTATORS)
    more = ["event-number", "curve-count"]
    sides = set()
    for seed in range(8):
        s = make_plot(cfg_with(more).set("event-number", count=[1, 3]).set("curve-count", count=[1, 2]), seed)
        b = make_plot(load().only(more).set("event-number", count=[1, 3]).set("curve-count", count=[1, 2]), seed)
        got, want = rows(s, "x.png", cols), rows(b, "x.png", cols)
        assert [{k: r[k] for k in KEPT} for r in got] == [{k: r[k] for k in KEPT} for r in want]
        (side,) = s.runs[KEY].values["side"]
        sides.add(side)
        (W, H), (w, h) = s.image.size, b.image.size
        assert (W, H) == ((2 * w, h) if side == "right" else (w, 2 * h))  # the plot keeps its size
        g = s.geometry["axes"]
        assert g["zoom"]["rows"] is False and g["main"]["rows"]
        (x0, y0, ww, hh), (zx, zy, *_) = g["main"]["pos"], g["zoom"]["pos"]
        assert zx > x0 + ww if side == "right" else zy + g["zoom"]["pos"][3] < y0  # beside, not over it
    assert sides == {"right", "bottom"}


def test_the_same_lines_on_a_stretch_around_an_event():
    cfg = cfg_with(["event-number"]).set("event-number", count=[1, 4])
    for seed in range(10):
        s = make_plot(cfg, seed)
        (c,) = s.curves
        curve, branch, j = s.runs[KEY].values["event"][0]
        ev = c.lines[branch].drawn_events[j]
        (r,), ((lo, hi),) = s.runs[KEY].values["length"], s.runs[KEY].values["stretch_C"]
        assert 2 <= r <= 5
        assert lo == pytest.approx(max(ev.center - r * ev.p["width_K"] / 2, c.T[0]))
        assert hi == pytest.approx(min(ev.center + r * ev.p["width_K"] / 2, c.T[-1]))
        g = s.geometry["axes"]["zoom"]
        assert sorted(g["xlim"]) == pytest.approx(sorted((s.units.x(lo), s.units.x(hi))))
        inside = (c.x >= s.units.x(lo)) & (c.x <= s.units.x(hi))
        y0, y1 = sorted(g["ylim"])
        assert y0 <= c.y[inside].min() and c.y[inside].max() <= y1  # the line on the stretch is all shown
        span = c.y[inside].max() - c.y[inside].min()
        assert y1 - y0 == pytest.approx(1.1 * span, rel=1e-9)


def test_the_second_plot_is_drawn_with_the_curve_on_it():
    cfg = cfg_with(side=["right"]).set("base", noise="low", style="printout")
    for seed in range(3):
        s = make_plot(cfg, seed)
        a = ink(Image.open(io.BytesIO(s.output)))
        W, H = s.image.size
        x0, y0, w, h = s.geometry["axes"]["zoom"]["pos"]
        left, right = int(x0 * W) + 3, int((x0 + w) * W) - 3
        top, bottom = int(H - (y0 + h) * H) + 3, int(H - y0 * H) - 3
        assert (a[top:bottom, left:right] > 0.5).sum() > 200  # the copied curve
        check_scene(s)


def _own_figure(scene, m):
    """Makes the figure itself, as an item with several axes would: one axes."""
    def make(spec):
        fig, ax = plt.subplots(figsize=spec.figsize)
        return fig, {"main": ax}
    scene.spec.make_figure = make


def test_not_applied_to_panels_or_a_figure_made_by_another_item():
    with with_test_mutators() as cfg:
        s = make_plot(cfg.update({"mutators": {KEY: {"on": True}, "test-panels": {"on": True}}}), 1)
        assert len(s.panels) == 4 and all("zoom" not in p.geometry["axes"] for p in s.panels)
        assert all(p.runs[KEY].values["not_applied"] == ["a panel of a figure"] for p in s.panels)
        base = make_plot(cfg.only(["test-strips"]), 2)  # test-strips makes the figure after it, at the draw stage
        s = make_plot(cfg.update({"mutators": {KEY: {"on": True}, "test-strips": {"on": True}}}), 2)
        assert s.runs[KEY].values["not_applied"] == ["the figure is made by another item"]
        assert s.output == base.output
        first = Mutator(9361, "test-own-figure", "draw", {}, _own_figure, order=108)  # before it
        MUTATORS[first.key] = first
        try:
            cfg = cfg.update({"mutators": {first.key: {"on": True, "p": 1}}})
            base = make_plot(cfg, 3)
            s = make_plot(cfg.set(KEY, on=True), 3)
        finally:
            MUTATORS.pop(first.key)
        assert s.runs[KEY].values == {"not_applied": ["the figure is made by another item"]}
        assert s.output == base.output


def test_points_on_the_drawn_lines():
    cfg = cfg_with(["event-number"]).set("event-number", count=[1, 3]).set("base", noise="low")
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(6)) >= 6


def test_limits():
    for name, bad in (("length", 1), ("length", [0.5, 2]), ("side", ["left"]), ("side", [])):
        with pytest.raises(ConfigError):
            cfg_with(**{name: bad})
    cfg_with(length=[1.001, 100], side="bottom")


def test_other_draws_stay():
    with with_test_mutators() as cfg:
        for seed in range(5):
            a = make_plot(cfg.only(["test-float"]), seed)
            b = make_plot(cfg.only(["test-float", KEY]), seed)
            assert a.runs["test-float"].values == b.runs["test-float"].values
            assert np.array_equal(a.curves[0].noisy, b.curves[0].noisy) and a.knobs == b.knobs
