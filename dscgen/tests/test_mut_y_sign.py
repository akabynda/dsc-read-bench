"""Item 50, y-sign."""
import numpy as np
import pytest

from dscgen import MUTATORS, ConfigError, PlotFailed, load, make_plot

from .helpers import with_test_mutators
from .helpers_labels import label_rows
from .helpers_pixels import in_box
from .helpers_scale import SPREAD, printed_scale, probed, with_on

KEY = "y-sign"


def test_printed_numbers_grow_down_and_match_the_label_columns():
    """The numbers printed on the vertical axis, read at their pixel places, grow downward and give ylim0 at the
    bottom edge, ylim1 at the top edge and event_y at the event's point: the base's numbers with the other sign."""
    base = load()  # loaded before the probe is registered: load() wants a protocol file for every mutator
    with probed(base.only([KEY])) as cfg:
        n = 0
        for seed in range(10):
            s, b = make_plot(cfg, seed), make_plot(base, seed)
            if s.geometry["y_offset_text"]:
                continue  # numbers printed with a common factor or offset: not read here
            (r,), (rb,) = label_rows(s), label_rows(b)
            value_at, per_px = printed_scale(s)
            assert per_px > 0  # the numbers grow downward
            pts = dict(zip(s.points["names"], s.image.xy))
            bottom, top = pts[("box_bl",)][1], pts[("box_tl",)][1]
            tol = 4 * abs(per_px)  # the middle of a number's box lies up to 2.5 px off its tick
            assert value_at(bottom) == pytest.approx(r["ylim0"], abs=tol) and r["ylim0"] > r["ylim1"]
            assert value_at(top) == pytest.approx(r["ylim1"], abs=tol)
            kind = "tg" if r["tg_C"] is not None else "peak"
            assert value_at(r[f"{kind}_y"]) == pytest.approx(r["event_y"], abs=tol)
            for col in ("ylim0", "ylim1", "event_y"):
                assert r[col] == pytest.approx(-rb[col], abs=1e-12)
            assert r["y_sign"] == -1 and rb["y_sign"] is None
            n += 1
        assert n >= 7


def test_the_drawing_stays():
    for seed in range(6):
        s, b = make_plot(load().only([KEY]), seed), make_plot(load(), seed)
        assert np.allclose(in_box(s), in_box(b), atol=1e-6)
        assert s.spec.limits["y"].inverted and np.array_equal(s.curves[0].y, -b.curves[0].y)


def test_with_the_offset_the_sign_is_turned_last():
    cfg = load().only([KEY, "y-offset"]).set("y-offset", offset=[1, 2])
    for seed in range(6):
        s, b = make_plot(cfg, seed), make_plot(load(), seed)
        (r,), (rb,) = label_rows(s), label_rows(b)
        added = r["y_offset"]
        for col in ("ylim0", "ylim1", "event_y"):
            assert r[col] == pytest.approx(-(rb[col] + added))
        assert np.allclose(in_box(s), in_box(b), atol=1e-6)


def test_several_curves_and_events():
    cfg = load().only([KEY, "curve-count", "event-number"]).set("curve-count", count=[2, 4]).set("event-number",
                                                                                                count=[1, 3])
    base = cfg.only(["curve-count", "event-number"])
    for seed in range(6):
        try:
            s, b = make_plot(cfg, seed), make_plot(base, seed)
        except PlotFailed:
            continue
        for c, cb in zip(s.curves, b.curves):
            assert np.array_equal(c.y, -cb.y)
        assert np.allclose(in_box(s), in_box(b), atol=1e-6)


def test_no_parameters():
    with pytest.raises(ConfigError):
        load().set(KEY, sign=-1)
    load().set(KEY, p=0.5)


def screen_order(s):
    """Curves from the bottom of the picture up, by the middle of each drawn line as a share of the frame's height."""
    lo, hi = s.geometry["ylim"]  # the values at the bottom and at the top edge
    middle = [np.nanmedian((c.y - lo) / (hi - lo)) for c in s.curves]
    return list(np.argsort(middle))


def test_curves_keep_their_order_on_the_screen_after_a_placement_rule_that_moves_the_maps():
    """A placement rule that moves the curves apart by wrapping their maps (as item 88 does) runs first; the sign is
    turned after it, so the curves stay in their places on the picture."""
    cfg = load().only([KEY, "curve-count"]).set("curve-count", count=[2, 4])
    base = cfg.only(["curve-count"])
    with with_on(cfg, SPREAD) as cfg, with_on(base, SPREAD) as base:
        for seed in range(6):
            s, b = make_plot(cfg, seed), make_plot(base, seed)
            assert screen_order(s) == screen_order(b) == list(range(len(s.curves)))  # curve i is moved up by i steps
            for c, cb in zip(s.curves, b.curves):
                assert np.allclose(c.y, -cb.y)
            assert np.allclose(in_box(s), in_box(b), atol=1e-6)


def test_branches_turn_once():
    """A branch's map that calls its curve's map (the core's test-branch) is turned once, like every other line."""
    with with_test_mutators() as cfg:
        cfg = cfg.only([KEY, "test-branch"])
        base = cfg.only(["test-branch"])
        for seed in range(4):
            s, b = make_plot(cfg, seed), make_plot(base, seed)
            for c, cb in zip(s.curves, b.curves):
                for line, lb in zip(c.lines, cb.lines):
                    assert np.allclose(line.y, -lb.y) and np.allclose(line.y_clean, -lb.y_clean)
            assert np.allclose(in_box(s), in_box(b), atol=1e-6)


def test_runs_after_every_other_layout_mutator_and_after_the_offset():
    layout = [m for m in MUTATORS.values() if m.stage == "layout" and m.key != KEY]
    assert all(m.run_order < MUTATORS[KEY].run_order for m in layout)
    assert MUTATORS["y-offset"].run_order < MUTATORS[KEY].run_order and SPREAD.run_order < MUTATORS[KEY].run_order
