"""Item 132, inset."""
import contextlib
import io

import numpy as np
import pytest
from PIL import Image

from dscgen import MUTATORS, ConfigError, load, make_plot
from dscgen.labels import columns, final_points, rows
from dscgen.mutator import Mutator

from .helpers import ink, with_test_mutators

KEY = "inset"
KEPT = ("seed", "curve", "branch", "event_number", "n_events", "event", "direction", "onset_C", "peak_C", "dH", "tg_C",
        "event_y", "mass_mg", "color", "label", "noise_sigma", "axis", "panel", "xlim0", "xlim1", "ylim0", "ylim1",
        "peak_x", "peak_y", "tg_x", "tg_y", "onset_x", "onset_y")
CORNERS = ("upper left", "upper right", "lower left", "lower right")


def cfg_with(more=(), **values):
    values = {"length": [2, 5], "size": [0.25, 0.4], "arrow": ["yes", "no"], **values}
    return load().only([KEY, *more]).set(KEY, **values)


def _grab(scene, m):
    """After the final layout, in scene.info: the inset's lines, limits and tick numbers, and the arrows drawn on the
    main axes (annotations with an arrow), the arrow's ends in display pixels."""
    def grab(scene, fig, axes):
        a = axes[KEY]
        box = a.get_tightbbox(fig.canvas.get_renderer())
        scene.info["cover_box"] = fig.transFigure.inverted().transform(box.get_points()).ravel()
        scene.info["lines"] = [np.asarray(h.get_xydata(), float) for h in a.get_lines()]
        scene.info["limits"] = (a.get_xlim(), a.get_ylim())
        scene.info["numbers"] = [t.get_text() for t in a.get_yticklabels() + a.get_xticklabels() if t.get_text()]
        scene.info["arrows"] = [t for t in axes["main"].texts if getattr(t, "arrow_patch", None) is not None]
    scene.on("draw_final", grab)


LOCAL = [Mutator(9321, "test-inset-grab", "draw", {}, _grab)]


@contextlib.contextmanager
def local(cfg, on=("test-inset-grab",)):
    saved = {m.key: MUTATORS.get(m.key) for m in LOCAL}
    for m in LOCAL:
        MUTATORS[m.key] = m
    try:
        yield cfg.update({"mutators": {m.key: {"on": m.key in on, "p": 1} for m in LOCAL}})
    finally:
        for key, m in saved.items():
            if m is None:
                MUTATORS.pop(key, None)
            else:
                MUTATORS[key] = m


def box_pixels(s, name):
    """(left, top, right, bottom) pixels of an axes, from its position in figure fractions."""
    W, H = s.geometry["size"]
    x0, y0, w, h = s.geometry["axes"][name]["pos"]
    return x0 * W, H - (y0 + h) * H, (x0 + w) * W, H - y0 * H


def corner_ink(base, s):
    """Dark pixels (ink > 0.5) of the plot without the inset in the place the inset would take in each corner, with its
    numbers (recorded in shares of the axes), and the area of a place."""
    a = ink(Image.open(io.BytesIO(base.output)))
    L, T, R, B = box_pixels(s, "main")
    out, area = {}, 0
    for k, (x0, y0, x1, y1) in zip(CORNERS, s.runs[KEY].values["places"][0]):
        left, right = L + x0 * (R - L), L + x1 * (R - L)
        top, bottom = B - y1 * (B - T), B - y0 * (B - T)
        out[k] = int((a[int(top):int(bottom), int(left):int(right)] > 0.5).sum())
        area = (right - left) * (bottom - top)
    return out, area


def test_in_the_corner_where_least_is_drawn():
    more = ["event-number"]
    corners = set()
    for seed in range(16):
        s = make_plot(cfg_with(more).set("event-number", count=[1, 3]), seed)
        base = make_plot(load().only(more).set("event-number", count=[1, 3]), seed)
        assert s.geometry["axes"]["main"]["pos"] == base.geometry["axes"]["main"]["pos"]  # the layout stays
        counts, area = corner_ink(base, s)
        (corner,) = s.runs[KEY].values["corner"]
        corners.add(corner)
        assert counts[corner] <= min(counts.values()) + 0.01 * area, (seed, corner, counts)
    assert len(corners) >= 3


def test_no_rows_and_covered_points_flagged():
    cols = columns(MUTATORS)
    more = ["event-number", "curve-count"]
    covered = uncovered = beyond_frame = 0
    for seed in range(12):
        cfg = cfg_with(more, size=[0.4, 0.45]).set("event-number", count=[2, 4]).set("curve-count", count=[1, 3])
        with local(cfg.set("base", noise="low")) as probed:
            s = make_plot(probed, seed)
        b = make_plot(load().only(more).set("event-number", count=[2, 4]).set("curve-count", count=[1, 3])
                      .set("base", noise="low"), seed)
        got, want = rows(s, "x.png", cols), rows(b, "x.png", cols)
        assert [{k: r[k] for k in KEPT} for r in got] == [{k: r[k] for k in KEPT} for r in want]
        assert s.geometry["axes"][KEY]["rows"] is False
        frame_left, frame_top, frame_right, frame_bottom = box_pixels(s, KEY)
        x0, y0, x1, y1 = s.info["cover_box"]
        W, H = s.geometry["size"]
        left, top, right, bottom = x0 * W, H - y1 * H, x1 * W, H - y0 * H
        a = ink(Image.open(io.BytesIO(s.output)))
        for r in got:
            for k in ("onset", "peak", "tg"):
                if r[f"{k}_x"] is None:
                    continue
                x, y = r[f"{k}_x"], r[f"{k}_y"]
                under = left <= x <= right and top <= y <= bottom
                assert r[f"{k}_covered"] == int(under) or abs(x - left) < 2 or abs(x - right) < 2, (seed, k)
                covered += under
                beyond_frame += under and not (frame_left <= x <= frame_right and frame_top <= y <= frame_bottom)
                if not under and k != "onset" and r[f"{k}_covered"] == 0:
                    uncovered += 1
                    assert a[int(y) - 2:int(y) + 3, int(x) - 2:int(x) + 3].max() > 0.5, (seed, k)  # on ink
    assert covered and uncovered and beyond_frame  # ticks and labels cover points outside the inset frame too


def test_the_same_lines_on_a_stretch_with_an_arrow():
    cfg = cfg_with(["event-number"]).set("event-number", count=[1, 3])
    arrows = set()
    with local(cfg) as cfg:
        for seed in range(10):
            s = make_plot(cfg, seed)
            v = s.runs[KEY].values
            (c,) = s.curves
            (curve, branch, j), (r,), ((lo, hi),) = v["event"][0], v["length"], v["stretch_C"]
            ev = c.lines[branch].drawn_events[j]
            assert lo == pytest.approx(max(ev.center - r * ev.p["width_K"] / 2, c.T[0]))
            assert hi == pytest.approx(min(ev.center + r * ev.p["width_K"] / 2, c.T[-1]))
            (lines,), (xlim, ylim) = [s.info["lines"]], s.info["limits"]
            assert len(lines) == 1 and np.array_equal(lines[0][:, 0], c.x)  # the curve, copied whole
            assert sorted(xlim) == pytest.approx(sorted((s.units.x(lo), s.units.x(hi))))
            seen = (c.x >= min(xlim)) & (c.x <= max(xlim))
            assert min(ylim) <= c.y[seen].min() and c.y[seen].max() <= max(ylim)
            assert s.info["numbers"]  # its own numbers
            (want,) = v["arrow"]
            drawn = v.get("arrow_drawn", [False])[0]
            assert len(s.info["arrows"]) == int(drawn) and (drawn <= (want == "yes"))
            arrows.add(drawn)
    assert arrows == {True, False}


def test_without_events_no_inset():
    found = 0
    for seed in range(12):
        s = make_plot(cfg_with(["event-number"]).set("event-number", count=[0, 1]), seed)
        if not s.curves[0].drawn_events:
            found += 1
            assert KEY not in s.geometry["axes"] and s.runs[KEY].values["event"] == [None]
    assert found


def test_limits():
    for name, bad in (("length", 1), ("size", 0), ("size", [0.2, 0.5]), ("arrow", ["maybe"])):
        with pytest.raises(ConfigError):
            cfg_with(**{name: bad})
    cfg_with(length=[1.001, 50], size=[0.01, 0.499], arrow="no")


def test_other_draws_stay():
    with with_test_mutators() as cfg:
        for seed in range(5):
            a = make_plot(cfg.only(["test-float"]), seed)
            b = make_plot(cfg.only(["test-float", KEY]), seed)
            assert a.runs["test-float"].values == b.runs["test-float"].values
            assert np.array_equal(a.curves[0].noisy, b.curves[0].noisy) and a.knobs == b.knobs
            pts = final_points(b)
            assert pts[("box_tl",)] == final_points(a)[("box_tl",)]
