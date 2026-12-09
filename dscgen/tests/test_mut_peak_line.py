"""Item 126, peak-line."""
import io

import numpy as np
import pytest
from PIL import Image

from dscgen import MUTATORS, ConfigError, PlotFailed, load, make_plot
from dscgen.labels import columns, rows
from dscgen.mutators.peak_line import fwhm

from .helpers import with_test_mutators
from .test_points import check_scene

PEAKS = ["melting", "crystallization"]


def cfg_with(more=(), **values):
    cfg = load().only(["peak-line", *more])
    return cfg.set("peak-line", **values) if values else cfg


def several(**values):
    return (cfg_with(("event-number", "curve-count"), **values).set("event-number", count=[1, 3])
            .set("curve-count", count=[1, 2]))


_MADE = {}


def made():
    """Plots with one to three events on one or two curves, every peak marked, offsets from [1, 3]; made once."""
    if not _MADE:
        cfg = several(offset=[1, 3], events=["all"])
        _MADE["several"] = []
        for seed in range(10):
            try:
                _MADE["several"].append(make_plot(cfg, seed))
            except PlotFailed:
                continue
    return _MADE["several"]


def center(ev):
    return ev.truth["peak_C"] if ev.truth["peak_C"] is not None else ev.truth["tg_C"]


def bounds(c, ev):
    """The ends of the recording and half the way to each neighbouring event, °C."""
    here = center(ev)
    others = [center(e) for e in c.drawn_events if e is not ev]
    return (max([c.T[0]] + [(here + t) / 2 for t in others if t < here]),
            min([c.T[-1]] + [(here + t) / 2 for t in others if t > here]))


def to_pixels(s, xy):
    """Plot units of the main axes -> pixels of the saved image, from the recorded limits and box."""
    pts = dict(zip(s.points["names"], s.image.xy))
    (left, top), (right, _), (_, bottom) = pts[("box_tl",)], pts[("box_tr",)], pts[("box_bl",)]
    (x0, x1), (y0, y1) = s.geometry["xlim"], s.geometry["ylim"]
    x, y = np.asarray(xy, float).reshape(-1, 2).T
    return np.column_stack([left + (x - x0) / (x1 - x0) * (right - left),
                            bottom - (y - y0) / (y1 - y0) * (bottom - top)])


def distance_to_segments(px, segments):
    """Distance of each pixel point (N, 2) to the nearest of the segments (pairs of pixel points)."""
    best = np.full(len(px), np.inf)
    for a, b in segments:
        d = b - a
        t = np.clip(((px - a) @ d) / (d @ d), 0, 1)
        best = np.minimum(best, np.hypot(*(px - (a + t[:, None] * d)).T))
    return best


def changed_pixels(s, b):
    """Centres of the pixels that differ between the two plots' images."""
    a1 = np.asarray(Image.open(io.BytesIO(s.output)).convert("RGB"), float)
    a0 = np.asarray(Image.open(io.BytesIO(b.output)).convert("RGB"), float)
    return np.argwhere(np.abs(a1 - a0).max(axis=2) > 30)[:, ::-1] + 0.5


def test_fwhm_is_the_generators_width():
    for seed in range(6):
        s = make_plot(load().set("base", event=PEAKS), seed)
        (c,) = s.curves
        (ev,) = c.drawn_events
        assert fwhm(c.fine, np.abs(ev.profile(c.fine))) == pytest.approx(ev.p["width_K"], abs=0.01)


def test_ends_are_t_widths_from_the_top_within_the_bounds():
    """T1 = top - t1·w and T2 = top + t2·w, w the peak's FWHM, cut at the ends of the recording and half the way to a
    neighbouring event; steps get no line."""
    n = cut = 0
    for s in made():
        t1, t2 = s.runs["peak-line"].values["offset"]
        assert 1 <= t1 <= 3 and 1 <= t2 <= 3
        for c in s.curves:
            for ev in c.drawn_events:
                if ev.is_step:
                    assert "peak-line" not in ev.info
                    continue
                (T1, T2), = ev.info["peak-line"]["ends_C"]
                low, high = bounds(c, ev)
                w, top = ev.p["width_K"], ev.truth["peak_C"]
                assert T1 == pytest.approx(max(top - t1 * w, low), abs=0.01 * t1)
                assert T2 == pytest.approx(min(top + t2 * w, high), abs=0.01 * t2)
                assert low <= T1 < top < T2 <= high
                cut += (T1 == low) + (T2 == high)
                n += 1
    assert n >= 15 and cut >= 3


def test_only_the_segment_is_added_between_points_of_the_drawn_curve():
    """The label rows are those of the plot without the mutator; the image changes only along the segments joining
    the drawn curve's points at T1 and T2."""
    cols = columns(MUTATORS)
    for s in made()[:6]:
        b = make_plot(several(offset=[1, 3]).set("peak-line", on=False), s.seed)
        assert rows(s, "x.png", cols) == rows(b, "x.png", cols)
        segments = []
        for c in s.curves:
            for ev in c.drawn_events:
                if "peak-line" in ev.info:
                    x = s.units.x(np.array(ev.info["peak-line"]["ends_C"][0]))
                    segments.append(to_pixels(s, np.column_stack([x, np.interp(x, c.x, c.y)])))
        changed = changed_pixels(s, b)
        assert changed.size and distance_to_segments(changed, segments).max() < 2.5, s.seed


def test_one_per_curve():
    cfg = (load().only(["peak-line", "event-number", "curve-count"]).set("event-number", count=[3, 3])
           .set("curve-count", count=[2, 3]).set("peak-line", events=["one per curve"]))
    for seed in range(5):
        try:
            s = make_plot(cfg, seed)
        except PlotFailed:
            continue
        for c in s.curves:
            marked = [ev for ev in c.drawn_events if "peak-line" in ev.info]
            assert len(marked) == min(1, sum(not ev.is_step for ev in c.drawn_events))
            assert all(not ev.is_step for ev in marked)


def test_points_stay_on_the_curves():
    cfg = several().set("base", noise="low")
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
        cfg = (base.only(["peak-line", "event-number", "test-branch"]).set("base", event=PEAKS)
               .set("event-number", count=[1, 2]).set("peak-line", events=["one per curve"]))
        for seed in range(8):
            s = make_plot(cfg, seed)
            for c in s.curves:
                marked = [[line.branch, ev.index] for line in c.lines for ev in line.drawn_events
                          if "peak-line" in ev.info]
                assert len(marked) == 1 and len(c.branches) == 1
                assert c.info["peak-line"]["peak"] == marked
                seen.add(marked[0][0])
    assert seen == {0, 1}


def test_limits():
    for values in ({"offset": [0.9, 2]}, {"offset": [2, 1.5]}, {"line": ["dotted"]}, {"events": ["some"]}):
        with pytest.raises(ConfigError):
            cfg_with(**values)
    s = make_plot(cfg_with(offset=[1, 1], line=["dashed"]).set("base", event=PEAKS), 2)
    (ev,) = s.curves[0].drawn_events
    T1, T2 = ev.info["peak-line"]["ends_C"][0]
    assert T2 - T1 == pytest.approx(2 * ev.p["width_K"], abs=0.02)
