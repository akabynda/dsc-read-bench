"""Item 49, y-offset."""
import contextlib

import numpy as np
import pytest

from dscgen import MUTATORS, ConfigError, PlotFailed, load, make_plot
from dscgen.draw import fraction_to_pixels
from dscgen.labels import columns, rows
from dscgen.mutator import Mutator

from .helpers import with_test_mutators

KEY = "y-offset"


def _keep_y_numbers(scene, m):
    """At draw_final: each printed number of the vertical axis inside the frame, with the pixel row of its middle in
    the saved image."""
    def keep(scene, fig, axes):
        ax, dpi = axes["main"], scene.spec.dpi
        size = tuple(int(v + 1e-8) for v in fig.get_size_inches() * dpi)
        renderer = fig.canvas.get_renderer()
        low, high = sorted(ax.get_ylim())
        out = []
        for t in ax.get_yticklabels():
            if t.get_text() and t.get_visible() and low <= t.get_position()[1] <= high:
                box = t.get_window_extent(renderer)
                frac = fig.transFigure.inverted().transform([[(box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2]])
                out.append((t.get_text(), float(fraction_to_pixels(frac, fig, dpi, size)[0, 1])))
        scene.info["y_numbers"] = out
    scene.on("draw_final", keep)


def _spread(scene, m):
    """A stand-in for a placement rule such as item 88's: with several curves, curve i is moved up by i times 1.5 of the
    widest drawn range, in plot units, by wrapping its y_map."""
    def place(scene):
        step = 1.5 * max(np.nanmax(y) - np.nanmin(y) for y in (c.y_map(c.noisy) for c in scene.curves))
        for i, c in enumerate(scene.curves):
            c.y_map = (lambda old, k: lambda v: old(v) + k)(c.y_map, i * step)
        return "spread"
    scene.rules.place_vertically = place


PROBE = Mutator(9201, "test-y-numbers", "draw", {}, _keep_y_numbers)
SPREAD = Mutator(9202, "test-spread", "layout", {}, _spread, order=88)  # where item 88 sets its rule


@contextlib.contextmanager
def with_on(cfg, *mutators):
    """cfg with these test mutators registered and on. While they are registered load() fails, as they have no
    protocol file: load configs before."""
    for m in mutators:
        MUTATORS[m.key] = m
    try:
        yield cfg.update({"mutators": {m.key: {"on": True, "p": 1} for m in mutators}})
    finally:
        for m in mutators:
            MUTATORS.pop(m.key, None)


def probed(cfg):
    """cfg with a probe on that keeps the printed vertical numbers and their pixel rows (printed_scale reads them)."""
    return with_on(cfg, PROBE)


def printed_scale(s):
    """The vertical numbers as printed, read at their pixel rows: (value at a pixel row, change per pixel down), from
    a straight line through the printed numbers. A number's box is centred about 2.5 px below its tick (the box holds
    the font's descent), so values read at a row are good to a few pixels."""
    values = [float(text.replace("\N{MINUS SIGN}", "-")) for text, _ in s.info["y_numbers"]]
    rows_px = [y for _, y in s.info["y_numbers"]]
    assert len(values) >= 3
    slope, intercept = np.polyfit(rows_px, values, 1)
    return (lambda y: slope * y + intercept), slope


def cfg_with(offset, *more):
    return load().only([KEY, *more]).set(KEY, offset=offset)


def in_box(scene):
    """The box corners and event points as shares of the main axes box, from its top-left corner: the drawing, whatever
    the layout. The corners of boxes drawn over the plot (a legend: points named cover_*) keep their size in pixels
    and are left out."""
    xy, names = scene.image.xy, scene.points["names"]
    tl, br = xy[names.index(("box_tl",))], xy[names.index(("box_br",))]
    keep = [i for i, name in enumerate(names) if not name[0].startswith("cover")]
    return (xy[keep] - tl) / (br - tl)


def label_rows(s):
    return rows(s, "x.png", columns(MUTATORS))


def test_offset_is_the_drawn_share_of_the_height_range_up_or_down():
    signs = set()
    for seed in range(12):
        s, b = make_plot(cfg_with([0.5, 3]), seed), make_plot(load(), seed)
        (share,), (sign,) = s.runs[KEY].values["offset"], s.runs[KEY].values["sign"]
        signs.add(sign)
        (c,), (cb,) = s.curves, b.curves
        span = np.max(cb.y) - np.min(cb.y)  # the base curve as drawn
        (added,) = s.runs[KEY].values["y_offset"]
        assert 0.5 <= share <= 3 and added == pytest.approx(sign * share * span)
        assert np.allclose(c.y, cb.y + added) and np.allclose(c.y_clean, cb.y_clean + added)
        for r in label_rows(s):
            assert r["y_offset"] == added
    assert signs == {-1, 1}


def test_printed_numbers_at_the_frame_edges_and_at_the_peak():
    """The numbers printed on the vertical axis, read at their pixel places, give ylim0 at the bottom edge, ylim1 at
    the top edge and event_y at the event's point; they are the base's plus the offset."""
    base = load()  # loaded before the probe is registered: load() wants a protocol file for every mutator
    with probed(cfg_with([1, 3])) as cfg:
        n = 0
        for seed in range(10):
            s, b = make_plot(cfg, seed), make_plot(base, seed)
            if s.geometry["y_offset_text"]:
                continue  # numbers printed with a common factor or offset: not read here
            (r,), (rb,) = label_rows(s), label_rows(b)
            value_at, per_px = printed_scale(s)
            pts = dict(zip(s.points["names"], s.image.xy))
            bottom, top = pts[("box_bl",)][1], pts[("box_tl",)][1]
            assert per_px < 0  # the numbers grow upward
            tol = 4 * abs(per_px)  # the middle of a number's box lies up to 2.5 px off its tick
            assert value_at(bottom) == pytest.approx(r["ylim0"], abs=tol)
            assert value_at(top) == pytest.approx(r["ylim1"], abs=tol)
            kind = "tg" if r["tg_C"] is not None else "peak"
            assert value_at(r[f"{kind}_y"]) == pytest.approx(r["event_y"], abs=tol)
            added = r["y_offset"]
            for col in ("ylim0", "ylim1", "event_y"):
                assert r[col] == pytest.approx(rb[col] + added, abs=1e-9 * max(1, abs(added)))
            n += 1
        assert n >= 7


def test_the_drawing_stays():
    for seed in range(6):
        s, b = make_plot(cfg_with([1, 3]), seed), make_plot(load(), seed)
        assert np.allclose(in_box(s), in_box(b), atol=1e-6)
        assert s.curves[0].drawn_events[0].truth == b.curves[0].drawn_events[0].truth


def test_one_offset_for_several_stacked_curves():
    cfg = cfg_with([1, 2], "curve-count", "event-number").set("curve-count", count=[2, 4]).set("event-number",
                                                                                              count=[1, 3])
    base = cfg.only(["curve-count", "event-number"])
    for seed in range(8):
        try:
            s, b = make_plot(cfg, seed), make_plot(base, seed)
        except PlotFailed:
            continue
        ys = np.concatenate([c.y for c in b.curves])
        (share,), (sign,) = s.runs[KEY].values["offset"], s.runs[KEY].values["sign"]
        added = sign * share * (ys.max() - ys.min())  # the range of all curves, in their places
        assert s.extra["y_offset"] == pytest.approx(added)
        for c, cb in zip(s.curves, b.curves):
            assert np.allclose(c.y, cb.y + added)
        assert np.allclose(in_box(s), in_box(b), atol=1e-6)


def test_zero_offset_is_the_base_plot():
    for seed in range(3):
        assert make_plot(cfg_with([0, 0]), seed).output == make_plot(load(), seed).output


def test_limits():
    for bad in ([-0.1, 1], [2, 1]):
        with pytest.raises(ConfigError):
            cfg_with(bad)
    cfg_with([0, 100])


def test_the_range_counts_every_line_of_each_curve():
    """With a branch on every curve (the core's test-branch: a copy of its events, lifted by half its highest event) R
    is the range of all lines, and each line gets the offset once, also a branch map that calls its curve's map."""
    with with_test_mutators() as cfg:
        cfg = cfg.only([KEY, "test-branch"]).set(KEY, offset=[1, 2])
        base = cfg.only(["test-branch"])
        wider = 0
        for seed in range(8):
            s, b = make_plot(cfg, seed), make_plot(base, seed)
            (share,), (sign,) = s.runs[KEY].values["offset"], s.runs[KEY].values["sign"]
            ys = np.concatenate([line.y for c in b.curves for line in c.lines])
            span = ys.max() - ys.min()
            added = s.extra["y_offset"]
            assert added == pytest.approx(sign * share * span)
            for c, cb in zip(s.curves, b.curves):
                for line, lb in zip(c.lines, cb.lines):
                    assert np.allclose(line.y, lb.y + added) and np.allclose(line.y_clean, lb.y_clean + added)
            curves_only = np.concatenate([c.y for c in b.curves])
            wider += span > curves_only.max() - curves_only.min() + 1e-9
            assert np.allclose(in_box(s), in_box(b), atol=1e-6)
        assert wider >= 4  # the branches widen the range on these plots: the test tells the two apart


def test_the_offset_comes_after_a_placement_rule_that_moves_the_maps():
    """A placement rule that moves the curves apart by wrapping their maps (as item 88 does) runs first: R is the drawn
    range after the spacing, and every curve moves by the same offset."""
    cfg = cfg_with([1, 2], "curve-count").set("curve-count", count=[2, 4])
    base = cfg.only(["curve-count"])
    with with_on(cfg, SPREAD) as cfg, with_on(base, SPREAD) as base:
        for seed in range(6):
            s, b = make_plot(cfg, seed), make_plot(base, seed)
            assert b.layout["layout"] == "spread"
            ys = np.concatenate([c.y for c in b.curves])
            (share,), (sign,) = s.runs[KEY].values["offset"], s.runs[KEY].values["sign"]
            added = s.extra["y_offset"]
            assert added == pytest.approx(sign * share * (ys.max() - ys.min()))
            for c, cb in zip(s.curves, b.curves):
                assert np.allclose(c.y, cb.y + added)
            assert np.allclose(in_box(s), in_box(b), atol=1e-6)


def test_runs_after_every_other_layout_mutator():
    layout = [m for m in MUTATORS.values() if m.stage == "layout" and m.key not in (KEY, "y-sign")]  # 50 turns the sign
    assert all(m.run_order < MUTATORS[KEY].run_order for m in layout)
    assert MUTATORS[KEY].run_order > SPREAD.run_order  # after item 88's place
