"""Item 127, peak-limits."""
import io

import numpy as np
import pytest
from PIL import Image

from dscgen import MUTATORS, ConfigError, PlotFailed, load, make_plot
from dscgen.labels import columns, rows
from dscgen.mutators.peak_limits import SERIF, SIZE_PT

from .helpers import with_test_mutators
from .test_points import check_scene

PEAKS = ["melting", "crystallization"]


def cfg_with(more=(), **values):
    cfg = load().only(["peak-limits", *more])
    return cfg.set("peak-limits", **values) if values else cfg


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
    """Plot units of the main axes -> pixels of the saved image, from the recorded limits and box (also inverted)."""
    pts = dict(zip(s.points["names"], s.image.xy))
    (left, top), (right, _), (_, bottom) = pts[("box_tl",)], pts[("box_tr",)], pts[("box_bl",)]
    (x0, x1), (y0, y1) = s.geometry["xlim"], s.geometry["ylim"]
    x, y = np.asarray(xy, float).reshape(-1, 2).T
    return np.column_stack([left + (x - x0) / (x1 - x0) * (right - left),
                            bottom - (y - y0) / (y1 - y0) * (bottom - top)])


def changed_pixels(s, b):
    """Centres of the pixels that differ between the two plots' images."""
    a1 = np.asarray(Image.open(io.BytesIO(s.output)).convert("RGB"), float)
    a0 = np.asarray(Image.open(io.BytesIO(b.output)).convert("RGB"), float)
    return np.argwhere(np.abs(a1 - a0).max(axis=2) > 30)[:, ::-1] + 0.5


def mark_points(s):
    """Pixels of the marks' points on the drawn curve, with the peak's top pixel, per marked peak."""
    out = []
    for c in s.curves:
        for ev in c.drawn_events:
            if "peak-limits" in ev.info:
                x = s.units.x(np.array(ev.info["peak-limits"]["ends_C"][0]))
                ends = to_pixels(s, np.column_stack([x, np.interp(x, c.x, c.y)]))
                out.append((ends, to_pixels(s, ev.plot_points["peak"])[0]))
    return out


def test_ends_are_t_widths_from_the_top_within_the_bounds():
    """T1 = top - t1·w and T2 = top + t2·w, w the peak's FWHM, cut at the ends of the recording and half the way to a
    neighbouring event; steps get no marks."""
    n = cut = 0
    for s in made():
        t1, t2 = s.runs["peak-limits"].values["offset"]
        for c in s.curves:
            for ev in c.drawn_events:
                if ev.is_step:
                    assert "peak-limits" not in ev.info
                    continue
                (T1, T2), = ev.info["peak-limits"]["ends_C"]
                low, high = bounds(c, ev)
                w, top = ev.p["width_K"], ev.truth["peak_C"]
                assert T1 == pytest.approx(max(top - t1 * w, low), abs=0.01 * t1)
                assert T2 == pytest.approx(min(top + t2 * w, high), abs=0.01 * t2)
                assert low <= T1 < top < T2 <= high
                cut += (T1 == low) + (T2 == high)
                n += 1
    assert n >= 15 and cut >= 3


def test_only_the_marks_are_added_on_the_drawn_curve():
    """The label rows are those of the plot without the mutator; the image changes only within a mark's half height
    of the drawn curve's points at T1 and T2."""
    cols = columns(MUTATORS)
    half = SIZE_PT / 2 * 150 / 72
    for s in made()[:6]:
        b = make_plot(several(offset=[1, 3]).set("peak-limits", on=False), s.seed)
        assert rows(s, "x.png", cols) == rows(b, "x.png", cols)
        ends = np.concatenate([e for e, _ in mark_points(s)])
        changed = changed_pixels(s, b)
        assert changed.size
        near = np.abs(changed[:, None, :] - ends[None]).max(axis=2).min(axis=1)  # the nearest end, in the max norm
        assert near.max() < half + 2, s.seed


@pytest.mark.parametrize("inverted", [False, True])
def test_ticks_cross_the_curve_and_brackets_open_toward_the_peak(inverted):
    """A tick is a vertical bar through the point, a mark high; a bracket's serifs, at its top and bottom, point
    toward the peak on the screen, also with the x axis inverted."""
    half = SIZE_PT / 2 * 150 / 72
    serif = SERIF * half
    with with_test_mutators() as base:
        cfg = (base.only(["peak-limits", "test-invert-x"] if inverted else ["peak-limits"])
               .set("base", event=PEAKS, noise="low", style="plain").set("peak-limits", events=["all"]))
        for mark in ("tick", "bracket"):
            for seed in range(3):
                s = make_plot(cfg.set("peak-limits", mark=[mark]), seed)
                b = make_plot(cfg.set("peak-limits", on=False), seed)
                changed = changed_pixels(s, b)
                ((ends, top),) = mark_points(s)
                for (x, y) in ends:
                    near = changed[(np.abs(changed[:, 0] - x) < half) & (np.abs(changed[:, 1] - y) < half + 2)]
                    dx = near[:, 0] - x
                    assert np.ptp(near[np.abs(dx) < 1.5, 1]) > 2 * half - 3  # the bar, a mark high
                    rims = near[np.abs(np.abs(near[:, 1] - y) - half) < 1.5]  # the top and bottom rows
                    side = rims[:, 0] - x
                    if mark == "tick":
                        assert np.abs(side).max() < 2
                    else:
                        toward = np.sign(top[0] - x)
                        assert (side * toward).max() > serif - 1.5 and (side * toward).min() > -1.5, (seed, x)


def test_one_per_curve():
    cfg = (load().only(["peak-limits", "event-number", "curve-count"]).set("event-number", count=[3, 3])
           .set("curve-count", count=[2, 3]).set("peak-limits", events=["one per curve"]))
    for seed in range(5):
        try:
            s = make_plot(cfg, seed)
        except PlotFailed:
            continue
        for c in s.curves:
            marked = [ev for ev in c.drawn_events if "peak-limits" in ev.info]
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
        cfg = (base.only(["peak-limits", "event-number", "test-branch"]).set("base", event=PEAKS)
               .set("event-number", count=[1, 2]).set("peak-limits", events=["one per curve"]))
        for seed in range(8):
            s = make_plot(cfg, seed)
            for c in s.curves:
                marked = [[line.branch, ev.index] for line in c.lines for ev in line.drawn_events
                          if "peak-limits" in ev.info]
                assert len(marked) == 1 and len(c.branches) == 1
                assert c.info["peak-limits"]["peak"] == marked
                seen.add(marked[0][0])
    assert seen == {0, 1}


def test_limits():
    for values in ({"offset": [0.5, 2]}, {"offset": [2, 1.5]}, {"mark": ["arrow"]}, {"events": ["some"]}):
        with pytest.raises(ConfigError):
            cfg_with(**values)
    cfg_with(offset=[1, 1], mark=["bracket"], events=["one per curve"])
