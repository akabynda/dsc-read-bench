"""Item 23, range-width."""
import csv
import json

import numpy as np
import pytest

from dscgen import ConfigError, PlotFailed, generate, load, make_plot
from dscgen._bench import generator

from .helpers import with_test_mutators
from .test_points import check_scene


def cfg_with(width, *more):
    return load().only(["range-width", *more]).set("range-width", width=width)


def first_draw(s):
    """The base event's params as the base stream first draws them, before any mutator scales them."""
    k = s.knobs
    return generator.draw_params(k["noise"], k["baseline"], k["event"], np.random.default_rng(s.seed))


def extent(ev, T, level=0.02):
    """First and last temperature of T where the event's own profile moves by more than `level` of its height: for a
    peak where it is above level, for a step where it is between level and 1 - level (as the core places events)."""
    size = np.abs(ev.profile(T)) / ev.height
    moving = (size > level) & (size < 1 - level) if ev.is_step else size > level
    return T[moving][0], T[moving][-1]


def test_window_width_and_middle_follow_the_draws():
    cfg = cfg_with([30, 400])
    for seed in range(10):
        s = make_plot(cfg, seed)
        (width,) = s.runs["range-width"].values["width"]
        scale = width / 100
        w, c = s.window, s.curves[0]
        assert 30 <= width <= 400 and w.width == width
        assert c.T[0] == w.start and c.T[-1] == pytest.approx(w.start + width, abs=1e-9)
        assert c.T.size == 1001 and np.diff(c.T) == pytest.approx(0.1 * scale, rel=1e-9)  # the step scales too
        assert c.fine.size == round(width / 0.01) + 1  # the truth grid stays 0.01 K
        p0 = first_draw(s)
        assert w.mid == pytest.approx(p0["event_C"] + scale * (p0["window_mid_C"] - p0["event_C"]), abs=1e-9)
        x0, x1 = s.geometry["xlim"]
        assert x0 <= s.units.x(c.T[0]) and s.units.x(c.T[-1]) <= x1


def test_widths_scale_and_the_bow_stays():
    cfg = cfg_with([30, 400])
    for seed in range(12):
        s, base = make_plot(cfg, seed), make_plot(load(), seed)
        scale = s.window.width / 100
        (ev,), (ev0,) = s.curves[0].events, base.curves[0].events
        assert ev.kind == ev0.kind
        assert ev.p["width_K"] == pytest.approx(scale * ev0.p["width_K"], rel=1e-12)
        for q in ("height", "offset", "slope", "bow", "noise_sd", "skew"):
            assert ev.p[q] == ev0.p[q]  # the bow rule scaled with the width: the bend drawn stays
        c = s.curves[0]
        edges = np.array([s.window.mid - s.window.width / 2, s.window.mid + s.window.width / 2])
        assert c.baseline_at(edges) == pytest.approx(ev.p["offset"] + np.array([-1, 1]) * ev.p["slope"] + ev.p["bow"],
                                                     abs=1e-12)  # tilt and bend are set at the window edges
        t, t0 = ev.truth, ev0.truth
        if ev.is_step:
            assert t["tg_C"] - ev.center == pytest.approx(t0["tg_C"] - ev0.center, abs=0.011)
        else:  # the same shape stretched by `scale`: ΔH and the onset's distance from the top scale with it
            assert t["dH"] == pytest.approx(scale * t0["dH"], rel=2e-3)
            assert t["peak_C"] - t["onset_C"] == pytest.approx(scale * (t0["peak_C"] - t0["onset_C"]), abs=0.03)
            assert t["peak_C"] == pytest.approx(ev.center, abs=0.011)


def test_margin_scales_and_events_lie_whole_inside():
    """Each event's profile, measured on the truth grid, lies after the scaled margin or the event before it, and before
    the margin at the right."""
    cfg = cfg_with([30, 400], "event-number", "curve-count").set("event-number", count=[1, 5])         .set("curve-count", count=[1, 3])
    lone = 0
    for seed in range(16):
        s = make_plot(cfg, seed)
        w, r = s.window, s.rules
        assert r.margin_K == pytest.approx(5 * w.width / 100, rel=1e-12) and r.place_lone_event
        for c in s.curves:
            lone += len(c.events) == 1
            right_end = w.start + r.margin_K
            for ev in c.events:
                first, last = extent(ev, c.fine)
                assert first >= right_end - 1e-9
                right_end = last
            assert right_end <= w.start + w.width - r.margin_K + 1e-9
    assert lone > 3


def test_a_lone_event_is_placed_inside_the_window():
    """Placed as several are: its place is drawn on the placement stream, and its profile lies whole inside the
    margins of the window."""
    moved = 0
    for seed in range(8):
        s, base = make_plot(cfg_with([30, 400]), seed), make_plot(load(), seed)
        w, c = s.window, s.curves[0]
        (ev,), (ev0,) = c.events, base.curves[0].events
        first, last = extent(ev, c.fine)
        assert w.start + s.rules.margin_K - 1e-9 <= first and last <= w.start + w.width - s.rules.margin_K + 1e-9
        assert c.fine[0] < first and last < c.fine[-1]
        moved += abs((ev.center - w.mid) - (w.width / 100) * (ev0.center - base.window.mid)) > 1e-6
    assert moved == 8


def test_windows_colder_than_absolute_zero_fail(tmp_path):
    cfg = cfg_with([1000, 1000])
    assert "start at -540 °C and its axis at -590 °C" in cfg.check()
    assert "WARNING" not in cfg_with([30, 500]).check()
    assert "axis at -278 °C" in cfg_with([30, 520]).check()  # starts at -252 °C, its axis 26 K further
    failed = set()
    made = 0
    for seed in range(16):
        try:
            s = make_plot(cfg, seed)
        except PlotFailed as e:
            assert str(e).startswith(("range-width: the window starts at", "range-width: the temperature axis starts"))
            failed.add(str(e).split(" at ")[0])
        else:
            assert s.window.start > -273 and min(s.geometry["xlim"]) >= s.units.x(-273.15)
            made += 1
    assert made and failed == {"range-width: the window starts", "range-width: the temperature axis starts"}
    out = generate(cfg, 6, 0, tmp_path / "set")
    assert sum(1 for _ in open(out / "failed.csv", encoding="utf-8")) > 1


def test_narrow_windows():
    """A curve keeps 1001 recorded points, so the drawn tops stay true in narrow windows; windows too narrow for the
    right answers fail the plot instead of stopping the run."""
    assert "span fewer than 20 points" in cfg_with([5, 50]).check()
    assert "span fewer" not in cfg_with([10, 50]).check()
    for width in (2, 10):
        cfg = cfg_with(width, "event-number").set("event-number", count=[1, 3]).set("base", event=["melting"])
        for seed in range(6):
            s = make_plot(cfg, seed)
            for c in s.curves:
                for ev in c.drawn_events:
                    drawn = np.abs(ev.profile(c.T))  # the event as recorded on the drawn grid
                    i = int(np.argmax(drawn))
                    assert drawn[i] == pytest.approx(ev.height, rel=5e-3)  # the true top is the height
                    # within half a recorded step of the top, which the truth finds within half its 0.01 K step
                    assert abs(c.T[i] - ev.truth["peak_C"]) <= (c.T[1] - c.T[0]) / 2 + 0.005 + 1e-9
    outcomes = {}
    for width in (0.001, 0.05, 0.2, 1):
        cfg = cfg_with(width, "event-number").set("event-number", count=[1, 3])
        # On the 0.05 K window seed 12 puts a peak at 120.24543 °C, closest to the last truth point (120.25).
        for seed in range(13):
            try:
                make_plot(cfg, seed)
                outcomes[width, "made"] = outcomes.get((width, "made"), 0) + 1
            except PlotFailed as e:
                assert str(e).startswith("range-width: ")
                outcomes[width, "failed"] = outcomes.get((width, "failed"), 0) + 1
    assert outcomes[0.001, "failed"] == 13 and outcomes[1, "made"] == 13
    assert outcomes[0.05, "failed"] == 1 and outcomes[0.05, "made"] == 12 and outcomes[0.2, "made"]


def test_points_on_the_drawn_line():
    cfg = cfg_with([30, 400], "event-number").set("base", noise="low").set("event-number", count=[1, 4])
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(8)) >= 8


def test_with_event_number_and_curve_count(tmp_path):
    cfg = cfg_with([30, 400], "event-number", "curve-count")
    out = generate(cfg, 12, 500, tmp_path / "set")
    rows = list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))
    for rec in map(json.loads, open(out / "plots.jsonl", encoding="utf-8")):
        (width,) = rec["mutators"]["range-width"]["width"]
        assert rec["window"]["width_K"] == width
        for c in rec["curves"]:
            assert c["T_end_C"] - c["T_start_C"] == pytest.approx(width, abs=1e-9)
    assert rows


def test_limits():
    for bad in ([0, 10], [-5, 10], [50, 40], [float("nan"), 10]):
        with pytest.raises(ConfigError):
            cfg_with(bad)
    assert load().set("range-width", width=0.5).mutators["range-width"]["width"] == [0.5, 0.5]


def test_other_draws_stay():
    with with_test_mutators() as cfg:
        for seed in range(5):
            a = make_plot(cfg.only(["test-float"]), seed)
            b = make_plot(cfg.only(["test-float", "range-width"]), seed)
            assert a.runs["test-float"].values == b.runs["test-float"].values
            assert a.knobs == b.knobs and a.mass_mg == b.mass_mg
            assert a.curves[0].events[0].kind == b.curves[0].events[0].kind
