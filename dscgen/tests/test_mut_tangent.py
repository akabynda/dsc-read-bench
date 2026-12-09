"""Item 125, tangent."""
import io

import numpy as np
import pytest
from PIL import Image

from dscgen import MUTATORS, ConfigError, PlotFailed, load, make_plot
from dscgen.labels import columns, rows

from .helpers import with_test_mutators
from .test_points import check_scene

PEAKS = ["melting", "crystallization"]
STEP = 0.01  # K: the truth grid, where the constructions are found


def cfg_with(more=(), **values):
    cfg = load().only(["tangent", *more]).set("base", event=PEAKS)
    return cfg.set("tangent", **values) if values else cfg


def several(**values):
    return (cfg_with(("event-number", "curve-count"), **values).set("event-number", count=[1, 3])
            .set("curve-count", count=[1, 2]))


_MADE = {}


def made(name):
    """The plots of a named config that can be made, made once for the tests of this file: "several" has one to three
    events on one or two curves, both edges and r from [0, 1]; "lone" one peak with both edges."""
    if name not in _MADE:
        cfg, seeds = {"several": (several(edge=["both"], beyond=[0, 1]), range(10)),
                      "lone": (cfg_with(edge=["both"]), range(16))}[name]
        out = []
        for seed in seeds:
            try:
                out.append(make_plot(cfg, seed))
            except PlotFailed:
                continue
        _MADE[name] = out
    return _MADE[name]


def drawn(s):
    """(curve, event, record) of every construction drawn on the plot."""
    return [(c, ev, k) for c in s.curves for ev in c.drawn_events for k in ev.info.get("tangent", {}).get("lines", [])]


def slope(seg):
    (x0, y0), (x1, y1) = seg
    return (y1 - y0) / (x1 - x0)


def at(seg, x):
    (x0, y0), _ = seg
    return y0 + slope(seg) * (x - x0)


def crossing(a, b):
    """Where the straight lines through segments a and b meet."""
    sa, sb = slope(a), slope(b)
    x = (at(b, 0) - at(a, 0)) / (sa - sb)
    return x, at(a, x)


def derivative(f, T):
    return float(np.diff(f(np.array([T - STEP, T + STEP])))[0] / (2 * STEP))


def test_the_leading_edge_is_the_construction_of_the_right_answers():
    """The edge the recording meets first gives the event's own onset: the same temperature, and the two lines meet at
    the onset point the label rows give, on heating and on cooling."""
    seen = set()
    cooling = several(edge=["both"]).update({"mutators": {"cooling": {"on": True, "direction": ["cooling"]}}})
    cooled = (make_plot(cooling, seed) for seed in (0, 2, 4))
    for direction, scenes in (("heating", made("several")), ("cooling", cooled)):
        for s in scenes:
            for c, ev, k in drawn(s):
                assert c.direction == direction
                if k["edge"] != ("low" if direction == "heating" else "high"):
                    continue
                assert k["cross_C"] == ev.truth["onset_C"]  # the same floats as the core's construction
                x, y = crossing(k["tangent"], k["beside"])
                assert x == pytest.approx(s.units.x(ev.truth["onset_C"]), abs=1e-9)
                height = abs(ev.plot_points["peak"][1] - y)
                assert abs(y - ev.plot_points["onset"][1]) < 1e-4 * height
                seen.add(direction)
    assert seen == {"heating", "cooling"}


def test_the_tangent_is_the_peaks_own_tangent_at_its_steepest_point():
    """Over the line along the curve without the peak, the tangent rises as the noise-free peak alone does at its
    steepest point; that line is the tangent of the curve without the peak at the intersection."""
    n = 0
    for s in made("several"):
        for c, ev, k in drawn(s):
            zero = c.y_map(np.zeros(1))[0]
            alone = derivative(lambda t: c.y_map(ev.profile(t)) - zero, k["steep_C"])
            assert slope(k["tangent"]) - slope(k["beside"]) == pytest.approx(alone, rel=1e-9)
            without = derivative(lambda t: c.y_map(c.baseline_at(t) + c.events_at(t) - ev.profile(t)), k["cross_C"])
            assert slope(k["beside"]) == pytest.approx(without, rel=1e-6, abs=1e-9 * abs(alone))
            size, T = np.abs(ev.profile(c.fine)), c.fine
            if k["edge"] == "high":  # run from the hot end
                size, T = size[::-1], -T[::-1]
            steepest = np.gradient(size, T)[: np.argmax(size) + 1].max()
            assert abs(alone) == pytest.approx(steepest * abs(c.y_map(np.ones(1))[0] - zero), rel=1e-6)
            n += 1
    assert n >= 20


def test_on_a_lone_peak_the_tangent_touches_the_noise_free_curve():
    """With no neighbour, the tangent's slope is the noise-free curve's at the steepest point and it passes through
    the curve there, up to the baseline's bend over the distance d between the steepest point and the intersection.
    The bow is at most 0.15 h at the window edge, 50 K away (b'' ≤ 1.2e-4 h/K²), d is at most about σ ≤ 6.4 K and the
    curve's slope there at least about 0.6 h/σ - 0.01 h/K: the slopes differ by under 1 % and the line misses the
    curve by b'' d² / 2 < 0.003 h."""
    n = 0
    for s in made("lone"):
        for c, ev, k in drawn(s):
            def curve(t):
                return c.y_map(c.baseline_at(t) + c.events_at(t))
            x = s.units.x(k["steep_C"])
            assert slope(k["tangent"]) == pytest.approx(derivative(curve, k["steep_C"]), rel=0.01)
            height = abs(ev.plot_points["peak"][1] - at(k["beside"], s.units.x(ev.truth["peak_C"])))
            assert abs(at(k["tangent"], x) - curve(np.array([k["steep_C"]]))[0]) < 0.003 * height
            n += 1
    assert n == 32


def test_the_trailing_edge_is_the_leading_one_mirrored():
    """A Gaussian peak's two constructions are mirror images about its top; a skewed peak's tail side is less steep."""
    gauss = skewed = 0
    for s in made("lone"):
        (c,) = s.curves
        (ev,) = c.drawn_events
        low, high = sorted(ev.info["tangent"]["lines"], key=lambda k: k["edge"] != "low")
        top = ev.truth["peak_C"]
        rise_low = slope(low["tangent"]) - slope(low["beside"])
        rise_high = slope(high["tangent"]) - slope(high["beside"])
        assert np.sign(rise_low) == -np.sign(rise_high)
        if ev.p["skew"] == 0:
            assert (top - low["cross_C"]) == pytest.approx(high["cross_C"] - top, abs=2 * STEP)
            assert (top - low["steep_C"]) == pytest.approx(high["steep_C"] - top, abs=2 * STEP)
            assert rise_low == pytest.approx(-rise_high, rel=1e-3)
            gauss += 1
        else:
            assert abs(rise_high) < abs(rise_low) and high["cross_C"] - top > top - low["cross_C"]
            skewed += 1
    assert gauss >= 5 and skewed >= 5


def test_lengths_beyond_the_intersection_and_beside_the_peak():
    """Both lines go on r peak widths (the FWHM) past the intersection; the tangent runs in to the height of the top,
    between the steepest point and the top; the line along the curve runs two widths out, not past the end of the
    recording or half the way to a neighbouring event."""
    n = 0
    for s in made("several"):
        (r,) = s.runs["tangent"].values["beyond"]
        for c, ev, k in drawn(s):
            w = k["width_K"]
            assert w == pytest.approx(ev.p["width_K"], abs=STEP)  # the generator's width is the FWHM
            inward = 1 if k["edge"] == "low" else -1
            x0 = s.units.x(k["cross_C"])
            (t_out, _), (t_in, _) = k["tangent"]
            (b_out, _), (b_in, _) = k["beside"]
            assert t_out == pytest.approx(x0 - inward * r * w, abs=1e-9)
            assert b_in == pytest.approx(x0 + inward * r * w, abs=1e-9)
            steep, top = s.units.x(k["steep_C"]), s.units.x(ev.truth["peak_C"])
            assert min(steep, top) <= t_in <= max(steep, top)
            here = ev.truth["peak_C"]
            others = [e.truth["peak_C"] if e.truth["peak_C"] is not None else e.truth["tg_C"]
                      for e in c.drawn_events if e is not ev]
            low = max([c.T[0]] + [(here + t) / 2 for t in others if t < here])
            high = min([c.T[-1]] + [(here + t) / 2 for t in others if t > here])
            limit = s.units.x(low if inward == 1 else high)
            want = x0 - inward * 2 * w
            want = max(want, min(limit, x0)) if inward == 1 else min(want, max(limit, x0))
            assert b_out == pytest.approx(want, abs=1e-9)
            n += 1
    assert n >= 20


def test_which_edges_and_peaks():
    """left and right are the screen's sides, also with the x axis inverted; one per curve marks one peak of each
    curve; steps get nothing."""
    with with_test_mutators() as base:
        for edge, inverted, want in (("left", False, {"low"}), ("right", False, {"high"}), ("both", False,
                                     {"low", "high"}), ("left", True, {"high"}), ("right", True, {"low"})):
            cfg = base.only(["tangent", "test-invert-x"] if inverted else ["tangent"]).set("base", event=PEAKS)
            for seed in range(2):
                s = make_plot(cfg.set("tangent", edge=[edge]), seed)
                assert {k["edge"] for _, _, k in drawn(s)} == want
    cfg = (load().only(["tangent", "event-number", "curve-count"]).set("event-number", count=[3, 3])
           .set("curve-count", count=[2, 3]).set("tangent", events=["one per curve"], edge=["left"]))
    for seed in range(6):
        try:
            s = make_plot(cfg, seed)
        except PlotFailed:
            continue
        for c in s.curves:
            marked = [ev for ev in c.drawn_events if "tangent" in ev.info]
            peaks = [ev for ev in c.drawn_events if not ev.is_step]
            assert len(marked) == min(1, len(peaks)) and all(not ev.is_step for ev in marked)
            if marked:
                assert c.info["tangent"]["peak"] == [[0, marked[0].index]]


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


def test_only_the_lines_are_added():
    """The label rows (limits, box, points, flags) are those of the plot without the mutator; the image changes only
    along the recorded lines, inside the axes box."""
    cols = columns(MUTATORS)
    for s in made("several")[:6]:
        b = make_plot(several().set("tangent", on=False), s.seed)
        assert rows(s, "x.png", cols) == rows(b, "x.png", cols)
        a1 = np.asarray(Image.open(io.BytesIO(s.output)).convert("RGB"), float)
        a0 = np.asarray(Image.open(io.BytesIO(b.output)).convert("RGB"), float)
        changed = np.argwhere(np.abs(a1 - a0).max(axis=2) > 30)[:, ::-1] + 0.5
        assert changed.size
        segments = [to_pixels(s, k[part]) for c, _, k in drawn(s) if c.axes_name == "main"
                    for part in ("tangent", "beside")]
        assert distance_to_segments(changed, segments).max() < 2.5, seed


def test_points_stay_on_the_curves():
    cfg = several(edge=["both"]).set("base", noise="low")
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
        cfg = (base.only(["tangent", "event-number", "test-branch"]).set("base", event=PEAKS)
               .set("event-number", count=[1, 2]).set("tangent", events=["one per curve"]))
        for seed in range(8):
            s = make_plot(cfg, seed)
            for c in s.curves:
                marked = [[line.branch, ev.index] for line in c.lines for ev in line.drawn_events
                          if "tangent" in ev.info]
                assert len(marked) == 1 and len(c.branches) == 1
                assert c.info["tangent"]["peak"] == marked
                seen.add(marked[0][0])
    assert seen == {0, 1}


def test_limits():
    for values in ({"beyond": [-0.1, 0.5]}, {"beyond": [0.5, 0.1]}, {"edge": ["up"]}, {"line": ["dotted"]},
                   {"events": ["some"]}):
        with pytest.raises(ConfigError):
            cfg_with(**values)
    cfg_with(beyond=[0, 0], edge=["left"], line=["dashed"], events=["one per curve"])
    s = make_plot(cfg_with(beyond=[0, 0], edge=["left"]), 3)
    (_, _, k), = drawn(s)
    assert k["tangent"][0][0] == pytest.approx(s.units.x(k["cross_C"]), abs=1e-9)  # r = 0: both end at the crossing
