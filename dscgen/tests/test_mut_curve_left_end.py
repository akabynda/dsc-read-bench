"""Item 25, curve-left-end."""
import io

import numpy as np
import pytest
from PIL import Image

from dscgen import ConfigError, PlotFailed, load, make_plot
from dscgen.draw import AxisLimits

from .helpers import with_test_mutators
from .test_points import check_scene

KEY = "curve-left-end"


def cfg_with(shift, *more):
    return load().only([KEY, *more]).set(KEY, shift=shift)


def extent(ev, T, level=0.02):
    """First and last temperature of T where the event's own profile moves by more than `level` of its height (for a
    step: between level and 1 - level), measured on its profile."""
    size = np.abs(ev.profile(T)) / ev.height
    moving = (size > level) & (size < 1 - level) if ev.is_step else size > level
    return T[moving][0], T[moving][-1]


def check_shares(s, c, step=0.1):
    """The shares by which the curve's recorded ends moved, against the drawn ones: the ways to the nearest event are
    measured on the events' profiles on the truth grid (0.01 K), independently of their reach, and a recorded end is
    the last grid point at or before its new start (the first at or after its new end), at most one step out."""
    w = s.window
    events = c.drawn_events or c.events
    ways = (min(extent(ev, c.fine)[0] for ev in events) - w.start, w.start + w.width - max(extent(ev, c.fine)[1]
                                                                                            for ev in events))
    moved = (c.T[0] - w.start, w.start + w.width - c.T[-1])
    for way, by, share in zip(ways, moved, c.info[KEY]["shift"]):
        assert share * way - step - 0.02 <= by <= share * way + 0.02, (s.seed, c.index, way, by, share)


def blue_columns(s):
    """Columns of the image holding the plain style's blue line, as shares of the axes box from its left edge."""
    a = np.asarray(Image.open(io.BytesIO(s.output)).convert("RGB"), float)
    blue = (a[..., 2] - a[..., 0] > 60) & (a[..., 2] > 120)
    pts = dict(zip(s.points["names"], s.image.xy))
    left, right = pts[("box_tl",)][0], pts[("box_tr",)][0]
    cols = np.flatnonzero(blue.any(axis=0))
    return (cols[0] - left) / (right - left), (cols[-1] + 1 - left) / (right - left)


def test_each_end_moves_by_its_share_of_the_way_to_the_nearest_event():
    """The ways are measured on the events' profiles on the truth grid, independently of their reach; each end is the
    recorded point at or just outside its new end, at most one 0.1 K step out."""
    for seed in range(12):
        s = make_plot(cfg_with([0, 1]), seed)
        (c,) = s.curves
        shares = c.info[KEY]["shift"]
        assert len(shares) == 2 and all(0 <= v <= 1 for v in shares)
        check_shares(s, c)
        low, high = c.info[KEY]["ends_C"][0]
        assert low - 0.1 - 1e-9 < c.T[0] <= low + 1e-9 and high - 1e-9 <= c.T[-1] < high + 0.1 + 1e-9


def test_drawn_line_ends_where_the_record_ends_and_the_axis_keeps_its_limits():
    cfg = cfg_with([0.3, 1]).set("base", style="plain", noise="low")
    for seed in range(8):
        s, b = make_plot(cfg, seed), make_plot(load().set("base", style="plain", noise="low"), seed)
        (c,) = s.curves
        assert s.geometry["xlim"] == pytest.approx(b.geometry["xlim"], abs=1e-9)  # the temperature axis as before
        x0, x1 = s.geometry["xlim"]
        want = ((s.units.x(c.T[0]) - x0) / (x1 - x0), (s.units.x(c.T[-1]) - x0) / (x1 - x0))
        got = blue_columns(s)
        box_w = s.geometry["pos"][2] * s.geometry["size"][0]
        assert got[0] == pytest.approx(want[0], abs=3 / box_w) and got[1] == pytest.approx(want[1], abs=3 / box_w)
        lo, hi = np.min(c.y), np.max(c.y)  # the vertical axis follows the drawn curve
        assert s.geometry["ylim"] == pytest.approx(AxisLimits().resolve(lo, hi), abs=1e-9)


def test_events_and_right_answers_stay():
    for seed in range(10):
        s, b = make_plot(cfg_with([1, 1]), seed), make_plot(load(), seed)
        (c,), (cb,) = s.curves, b.curves
        (ev,), (evb,) = c.drawn_events, cb.drawn_events
        assert ev.truth == evb.truth and np.array_equal(c.fine, cb.fine)
        first, last = extent(ev, c.fine)
        assert c.T[0] > first - 0.12 and c.T[-1] < last + 0.12  # at shift 1 the record spans the event, no more
        assert c.T[0] <= first + 0.02 and c.T[-1] >= last - 0.02  # and keeps it whole (0.02: reach against extent)
        keep = (cb.T >= c.T[0] - 1e-9) & (cb.T <= c.T[-1] + 1e-9)
        assert np.array_equal(c.T, cb.T[keep]) and np.array_equal(c.clean, cb.clean[keep])


def test_shift_zero_is_the_base_plot():
    for seed in range(4):
        s, b = make_plot(cfg_with([0, 0]), seed), make_plot(load(), seed)
        assert np.array_equal(s.curves[0].T, b.curves[0].T)
        assert s.output == b.output


@pytest.mark.parametrize("seed", [5, 28])
@pytest.mark.parametrize("coarse", [False, True])
def test_recording_covers_both_legs_of_a_loop(seed, coarse):
    cfg = load().only([KEY, "return-loop"])
    if coarse:
        cfg = cfg.set("record-step", on=True, step=0.5).set(KEY, shift=1).set("cooling", on=True, direction="cooling")
    s = make_plot(cfg, seed)
    (c,) = s.curves
    assert len(c.lines) == 2
    for line in c.lines:
        np.testing.assert_array_equal(line.T, c.T)
        (ev,) = line.drawn_events
        low, high = extent(ev, line.fine)
        assert line.T[0] <= low <= high <= line.T[-1]
        for kind in ("peak", "tg", "onset"):
            t = ev.truth[f"{kind}_C"]
            if t is not None:
                assert line.T[0] <= t <= line.T[-1]
                y = line.clean - ev.profile(line.T) if kind == "onset" else line.clean
                assert ev.plot_points[kind][1] == pytest.approx(np.interp(t, line.T, line.y_map(y)))


def test_empty_loop_keeps_the_sizing_event():
    cfg = cfg_with([1, 1], "return-loop", "event-number").set("event-number", count=[0, 1])
    s = make_plot(cfg, 1)
    (c,) = s.curves
    assert all(not line.drawn_events for line in c.lines)
    check_shares(s, c)


def test_record_step_grid_is_cut_and_keeps_its_spacing():
    cfg = cfg_with([0.2, 0.8], "record-step").set("record-step", step=[0.3, 0.5])
    for seed in range(8):
        s = make_plot(cfg, seed)
        (c,) = s.curves
        spacing = c.info["record-step"]["spacing_K"][0]
        assert np.allclose(np.diff(c.T), spacing)
        low, high = c.info[KEY]["ends_C"][0]
        w = s.window
        grid_end = w.start + spacing * np.floor(w.width / spacing * (1 + 1e-12))  # item 21's last point
        assert low - spacing < c.T[0] <= low + 1e-9
        assert min(high, grid_end) - 1e-9 <= c.T[-1] < high + spacing
        assert (c.T[0] - s.window.start) / spacing == pytest.approx(round((c.T[0] - s.window.start) / spacing))


def test_events_stay_whole_on_a_coarse_grid():
    """At shift 1 with item 21's coarsest step the recording still covers every event: its right answers and its
    extent, measured on its profile, lie between the recording's ends."""
    cfg = cfg_with([1, 1], "record-step", "event-number").set("record-step", step=[0.5, 0.5]).set("event-number",
                                                                                                  count=[1, 3])
    for seed in range(10):
        try:
            s = make_plot(cfg, seed)
        except PlotFailed:
            continue
        (c,) = s.curves
        for ev in c.drawn_events:
            first, last = extent(ev, c.fine)
            assert c.T[0] <= first + 0.02 and last - 0.02 <= c.T[-1], (seed, ev.index)
            for t in (ev.truth["onset_C"], ev.truth["peak_C"], ev.truth["tg_C"]):
                assert t is None or c.T[0] <= t <= c.T[-1], (seed, ev.index, t)


def test_start_hook_follows_the_new_start():
    cfg = cfg_with([0.3, 0.8], "start-hook").set("start-hook", ends="start", size=[0.5, 0.5], length=[0.02, 0.02])
    for seed in range(6):
        s = make_plot(cfg, seed)
        (c,) = s.curves
        hook = c.baseline_parts[-1]
        (sign,), (size,) = c.info["start-hook"]["sign"], c.info["start-hook"]["size"]
        assert hook(c.T[:1])[0] == pytest.approx(sign * size * c.highest.height)  # full size at the record's start
        assert c.T[0] > s.window.start


def test_curves_and_events_each_draw_their_own_shares():
    cfg = cfg_with([0, 1], "event-number", "curve-count").set("event-number", count=[0, 4]).set("curve-count",
                                                                                               count=[2, 4])
    without = cfg.only(["event-number", "curve-count"])
    seen_empty = 0
    for seed in range(10):
        try:
            s = make_plot(cfg, seed)
        except PlotFailed:
            continue
        assert s.geometry["xlim"] == pytest.approx(make_plot(without, seed).geometry["xlim"], abs=1e-9)
        for c in s.curves:
            shares = c.info[KEY]["shift"]
            assert len(shares) == 2
            check_shares(s, c)
            seen_empty += not c.drawn_events
        assert len({tuple(c.info[KEY]["shift"]) for c in s.curves}) == len(s.curves)
    assert seen_empty >= 1  # a curve without drawn events uses the event drawn for its sizes


def test_cooling_curves():
    with with_test_mutators() as cfg:
        cfg = cfg.only([KEY, "test-direction", "test-curves"]).set("test-curves", k=[2, 2]).set(KEY, shift=[0.4, 0.9])
        for seed in range(4):
            s = make_plot(cfg, seed)
            assert s.curves[-1].direction == "cooling"
            for c in s.curves:
                check_shares(s, c)


def test_points_are_on_the_drawn_line():
    cfg = cfg_with([0, 1]).set("base", noise="low")
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(12)) == 12


def test_limits():
    for bad in ([-0.1, 0.5], [0, 1.01], [0.7, 0.2]):
        with pytest.raises(ConfigError):
            cfg_with(bad)
    cfg_with([1, 1])
