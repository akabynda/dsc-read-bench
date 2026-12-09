"""Item 130, horizontal-line."""
import io

import numpy as np
import pytest
from PIL import Image

from dscgen import MUTATORS, ConfigError, PlotFailed, load, make_plot
from dscgen.labels import columns, rows

from .test_points import check_scene


def cfg_with(more=(), **values):
    cfg = load().only(["horizontal-line", *more])
    return cfg.set("horizontal-line", **values) if values else cfg


def changed_pixels(s, b):
    """Centres of the pixels that differ between the two plots' images."""
    a1 = np.asarray(Image.open(io.BytesIO(s.output)).convert("RGB"), float)
    a0 = np.asarray(Image.open(io.BytesIO(b.output)).convert("RGB"), float)
    return np.argwhere(np.abs(a1 - a0).max(axis=2) > 30)[:, ::-1] + 0.5


def row_of(s, y):
    """The pixel row of the plot-unit height y on the main axes."""
    pts = dict(zip(s.points["names"], s.image.xy))
    top, bottom = pts[("box_tl",)][1], pts[("box_bl",)][1]
    y0, y1 = s.geometry["ylim"]
    return bottom - (y - y0) / (y1 - y0) * (bottom - top)


def check_line(s, b, y):
    """The image changes only along the row of y, from the left side of the box to its right side."""
    pts = dict(zip(s.points["names"], s.image.xy))
    left, right = pts[("box_tl",)][0], pts[("box_tr",)][0]
    changed = changed_pixels(s, b)
    assert np.abs(changed[:, 1] - row_of(s, y)).max() < 1.5
    assert changed[:, 0].min() < left + 2 and changed[:, 0].max() > right - 2


def test_zero_only_when_it_is_on_the_scale():
    drawn = hidden = 0
    for seed in range(10):
        s = make_plot(cfg_with(level=["zero"], line=["solid"]), seed)
        b = make_plot(load(), seed)
        low, high = sorted(s.geometry["ylim"])
        on = low <= 0 <= high
        assert s.runs["horizontal-line"].values["drawn"] == [on]
        if on:
            check_line(s, b, 0.0)
            drawn += 1
        else:
            assert s.output == b.output
            hidden += 1
    assert drawn >= 3 and hidden >= 3


def test_the_level_where_a_random_curve_starts():
    """The noise-free curve's value at the start of recording: the left end on heating, the right end on cooling (a
    step recorded on cooling starts on its hot level)."""
    seen = set()
    for direction in ("heating", "cooling"):
        cfg = (cfg_with(("curve-count", "cooling"), level=["curve start"], line=["solid"])
               .set("curve-count", count=[1, 3]).set("cooling", direction=[direction], scope=["one for all"]))
        for seed in range(6):
            s = make_plot(cfg, seed)
            b = make_plot(cfg.set("horizontal-line", on=False), seed)
            (k,) = s.runs["horizontal-line"].values["curve"]
            c = s.curves[k]
            i = 0 if direction == "heating" else -1
            (y,) = s.runs["horizontal-line"].values["y"]
            assert y == c.y_clean[i]
            if not any(ev.is_step for ev in c.drawn_events):  # peaks end on the baseline
                height = max(abs(ev.plot_points["peak"][1] - y) for ev in c.drawn_events)
                assert abs(y - c.y_map(c.baseline_at(c.T[[i]]))[0]) < 1e-3 * height
            check_line(s, b, y)
            seen.add((direction, k > 0))
    assert seen == {("heating", False), ("heating", True), ("cooling", False), ("cooling", True)}


def test_label_rows_and_limits_stay():
    cols = columns(MUTATORS)
    cfg = (cfg_with(("event-number", "curve-count")).set("event-number", count=[1, 3])
           .set("curve-count", count=[1, 2]))
    n = 0
    for seed in range(5):
        try:
            s = make_plot(cfg, seed)
        except PlotFailed:
            continue
        b = make_plot(cfg.set("horizontal-line", on=False), seed)
        assert rows(s, "x.png", cols) == rows(b, "x.png", cols)
        n += s.output != b.output
    assert n >= 3


def test_points_stay_on_the_curves():
    cfg = cfg_with(level=["curve start"]).set("base", noise="low")
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(4)) == 4


def test_limits():
    for values in ({"level": ["one"]}, {"line": ["dash-dot"]}, {"level": []}):
        with pytest.raises(ConfigError):
            cfg_with(**values)
    cfg_with(level=["zero"], line=["dotted"])
