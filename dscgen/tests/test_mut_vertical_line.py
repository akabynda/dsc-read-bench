"""Item 129, vertical-line."""
import io

import numpy as np
import pytest
from PIL import Image

from dscgen import MUTATORS, ConfigError, PlotFailed, load, make_plot
from dscgen.labels import columns, rows

from .helpers import with_test_mutators
from .test_points import check_scene


def cfg_with(more=(), **values):
    cfg = load().only(["vertical-line", *more])
    return cfg.set("vertical-line", **values) if values else cfg


def several(**values):
    return (cfg_with(("event-number", "curve-count"), **values).set("event-number", count=[1, 3])
            .set("curve-count", count=[1, 2]))


def changed_pixels(s, b):
    """Centres of the pixels that differ between the two plots' images."""
    a1 = np.asarray(Image.open(io.BytesIO(s.output)).convert("RGB"), float)
    a0 = np.asarray(Image.open(io.BytesIO(b.output)).convert("RGB"), float)
    return np.argwhere(np.abs(a1 - a0).max(axis=2) > 30)[:, ::-1] + 0.5


def points(s):
    """Pixel points by name."""
    return dict(zip(s.points["names"], s.image.xy))


def test_through_the_top_or_tg_from_edge_to_edge_or_down_to_the_axis():
    """Each line is at the right answer's peak or Tg; from the bottom of the box to its top, or from the event's
    point to the bottom; the image changes only along it, also with the y axis inverted."""
    with with_test_mutators() as base:
        seen = set()
        for length in ("edge to edge", "curve to axis"):
            for inverted in (False, True):
                more = ["event-number", "test-printed"] if inverted else ["event-number"]
                cfg = (base.only(["vertical-line", *more]).set("event-number", count=[1, 3])
                       .set("vertical-line", length=[length], events=["all"], line=["solid"]))
                if inverted:
                    cfg = cfg.set("test-printed", how=["sign"])  # numbers of the other sign, the y axis inverted
                for seed in range(2):
                    try:
                        s = make_plot(cfg, seed)
                    except PlotFailed:
                        continue
                    b = make_plot(cfg.set("vertical-line", on=False), seed)
                    pts = points(s)
                    bottom = pts[("box_bl",)][1]
                    top_edge = pts[("box_tl",)][1]
                    (c,) = s.curves
                    columns_ = []
                    for j, ev in enumerate(c.drawn_events):
                        kind = "tg" if ev.is_step else "peak"
                        info = ev.info["vertical-line"]
                        assert info["x"] == [ev.plot_points[kind][0]]
                        x, y = pts[(kind, 0, j)]
                        (y0, y1), = info["y_ends"]
                        if length == "edge to edge":
                            assert (y0, y1) == tuple(s.geometry["ylim"])
                            columns_.append((x, top_edge, bottom))
                        else:
                            assert (y0, y1) == (ev.plot_points[kind][1], s.geometry["ylim"][0])
                            columns_.append((x, y, bottom))
                    changed = changed_pixels(s, b)
                    assert changed.size
                    ok = np.zeros(len(changed), bool)
                    for x, y_from, y_to in columns_:
                        here = np.abs(changed[:, 0] - x) < 1.5
                        ok |= here & (changed[:, 1] > y_from - 1.5) & (changed[:, 1] < y_to + 1.5)
                        assert changed[here, 1].max() > y_to - 2.5  # down to the bottom of the box
                        if length == "edge to edge":
                            assert changed[here, 1].min() < y_from + 2.5  # up to its top
                    assert ok.all(), (length, inverted, seed)  # nothing else changed
                    seen.add((length, inverted))
        assert len(seen) == 4


def test_label_rows_and_limits_stay():
    cols = columns(MUTATORS)
    n = 0
    for seed in range(4):
        try:
            s = make_plot(several(), seed)
        except PlotFailed:
            continue
        b = make_plot(several().set("vertical-line", on=False), seed)
        assert rows(s, "x.png", cols) == rows(b, "x.png", cols)
        n += s.output != b.output
    assert n >= 3


def test_which_events():
    """All events, peaks and steps, or one random event of each curve."""
    kinds = set()
    for which in ("all", "one per curve"):
        cfg = (load().only(["vertical-line", "event-number", "curve-count"]).set("event-number", count=[3, 3])
               .set("curve-count", count=[2, 3]).set("vertical-line", events=[which]))
        for seed in range(4):
            try:
                s = make_plot(cfg, seed)
            except PlotFailed:
                continue
            for c in s.curves:
                marked = [ev for ev in c.drawn_events if "vertical-line" in ev.info]
                assert len(marked) == (len(c.drawn_events) if which == "all" else 1)
                kinds |= {ev.is_step for ev in marked}
    assert kinds == {True, False}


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
    """One random event, a peak or a step, of each curve among the curve and its branches (test-branch: a copy of each
    curve's drawn events on a branch), recorded in the curve's info as [branch, event]."""
    seen = set()
    with with_test_mutators() as base:
        cfg = (base.only(["vertical-line", "event-number", "test-branch"])
               .set("event-number", count=[1, 2]).set("vertical-line", events=["one per curve"]))
        for seed in range(8):
            s = make_plot(cfg, seed)
            for c in s.curves:
                marked = [[line.branch, ev.index] for line in c.lines for ev in line.drawn_events
                          if "vertical-line" in ev.info]
                assert len(marked) == 1 and len(c.branches) == 1
                assert c.info["vertical-line"]["event"] == marked
                seen.add(marked[0][0])
    assert seen == {0, 1}


def test_limits():
    for values in ({"length": ["half"]}, {"line": ["dash-dot"]}, {"events": ["some"]}, {"line": []}):
        with pytest.raises(ConfigError):
            cfg_with(**values)
    cfg_with(length=["curve to axis"], line=["dotted"], events=["one per curve"])
