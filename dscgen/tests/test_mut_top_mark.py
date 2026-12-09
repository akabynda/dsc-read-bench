"""Item 128, top-mark."""
import io

import numpy as np
import pytest
from PIL import Image

from dscgen import MUTATORS, ConfigError, PlotFailed, load, make_plot
from dscgen.labels import columns, rows

from .helpers import with_test_mutators
from .test_points import check_scene

PEAKS = ["melting", "crystallization"]
PX_PER_PT = 150 / 72


def cfg_with(more=(), **values):
    cfg = load().only(["top-mark", *more])
    return cfg.set("top-mark", **values) if values else cfg


def several(**values):
    return (cfg_with(("event-number", "curve-count"), **values).set("event-number", count=[1, 3])
            .set("curve-count", count=[1, 2]))


def changed(s, b):
    """|difference| of the two plots' images, the largest over the channels, 0..255."""
    a1 = np.asarray(Image.open(io.BytesIO(s.output)).convert("RGB"), float)
    a0 = np.asarray(Image.open(io.BytesIO(b.output)).convert("RGB"), float)
    return np.abs(a1 - a0).max(axis=2)


def test_the_mark_is_centred_on_the_peak_point_and_sized_in_points():
    """The changed pixels around each peak point are centred on it (the marks are symmetric) and span the drawn size:
    a cross and a plus about as wide as high, a dash flat. The curve is drawn in blue, the mark in black over it."""
    cfg = cfg_with(events=["all"], size=[6, 14]).set("base", event=PEAKS, noise="low", style="plain")
    seen = set()
    for seed in range(9):
        mark = ("cross", "plus", "dash")[seed % 3]
        s = make_plot(cfg.set("top-mark", mark=[mark]), seed)
        b = make_plot(cfg.set("top-mark", on=False), seed)
        (size,) = s.runs["top-mark"].values["size"]
        d = changed(s, b)
        (c,) = s.curves
        (ev,) = c.drawn_events
        (x, y), = [xy for name, xy in zip(s.points["names"], s.image.xy) if name == ("peak", 0, 0)]
        r = int(size * PX_PER_PT / 2) + 3
        rows_, cols_ = np.mgrid[int(y) - r:int(y) + r + 1, int(x) - r:int(x) + r + 1]
        w = d[int(y) - r:int(y) + r + 1, int(x) - r:int(x) + r + 1]
        assert d.sum() == w.sum()  # nothing changed elsewhere
        cx, cy = (w * (cols_ + 0.5)).sum() / w.sum(), (w * (rows_ + 0.5)).sum() / w.sum()
        assert abs(cx - x) < 1 and abs(cy - y) < 1, (seed, mark, cx - x, cy - y)
        on = w > 30
        span_x = np.ptp(cols_[on]) + 1
        span_y = np.ptp(rows_[on]) + 1
        assert abs(span_x - size * PX_PER_PT) < 3.5, (seed, mark, span_x, size * PX_PER_PT)
        if mark == "dash":
            assert span_y < 5
        else:
            assert abs(span_y - span_x) < 3
        assert ev.info["top-mark"]["at"] == [list(ev.plot_points["peak"])]
        seen.add(mark)
    assert seen == {"cross", "plus", "dash"}


def test_label_rows_and_limits_stay():
    cols = columns(MUTATORS)
    n = 0
    for seed in range(4):
        try:
            s = make_plot(several(), seed)
        except PlotFailed:
            continue
        b = make_plot(several().set("top-mark", on=False), seed)
        assert rows(s, "x.png", cols) == rows(b, "x.png", cols)
        n += s.output != b.output
    assert n >= 3


def test_which_peaks():
    """All peaks or one per curve; steps never."""
    for which in ("all", "one per curve"):
        cfg = (load().only(["top-mark", "event-number", "curve-count"]).set("event-number", count=[3, 3])
               .set("curve-count", count=[2, 3]).set("top-mark", events=[which]))
        for seed in range(3):
            try:
                s = make_plot(cfg, seed)
            except PlotFailed:
                continue
            for c in s.curves:
                peaks = [ev for ev in c.drawn_events if not ev.is_step]
                marked = [ev for ev in c.drawn_events if "top-mark" in ev.info]
                assert all(not ev.is_step for ev in marked)
                assert len(marked) == (len(peaks) if which == "all" else min(1, len(peaks)))


def test_points_stay_on_the_curves():
    cfg = several(events=["all"]).set("base", noise="low")
    n = 0
    for seed in range(6):
        try:
            n += check_scene(make_plot(cfg, seed))
        except PlotFailed:
            continue
    assert n >= 6


def test_one_per_curve_counts_its_branches():
    """One random peak of each curve among the curve and its branches (test-branch: a copy of each curve's drawn
    events on a branch), recorded in the curve's info as [branch, event]."""
    seen = set()
    with with_test_mutators() as base:
        cfg = (base.only(["top-mark", "event-number", "test-branch"]).set("base", event=PEAKS)
               .set("event-number", count=[1, 2]).set("top-mark", events=["one per curve"]))
        for seed in range(8):
            s = make_plot(cfg, seed)
            for c in s.curves:
                marked = [[line.branch, ev.index] for line in c.lines for ev in line.drawn_events
                          if "top-mark" in ev.info]
                assert len(marked) == 1 and len(c.branches) == 1
                assert c.info["top-mark"]["peak"] == marked
                seen.add(marked[0][0])
    assert seen == {0, 1}


def test_limits():
    for values in ({"size": [0, 5]}, {"size": [8, 6]}, {"mark": ["star"]}, {"events": ["some"]}):
        with pytest.raises(ConfigError):
            cfg_with(**values)
    cfg_with(size=[0.5, 0.5], mark=["dash"], events=["one per curve"])
