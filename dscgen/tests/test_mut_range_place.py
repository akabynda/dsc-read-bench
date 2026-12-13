"""Item 24, range-place."""
import csv
import json

import numpy as np
import pytest

from dscgen import ConfigError, PlotFailed, generate, load, make_plot

from .helpers import with_test_mutators
from .test_points import check_scene


def cfg_with(middle, *more):
    return load().only(["range-place", *more]).set("range-place", middle=middle)


def test_the_middle_is_the_draw_and_a_lone_event_moves_with_it():
    cfg = cfg_with([-60, 900])
    for seed in range(10):
        s, base = make_plot(cfg, seed), make_plot(load(), seed)
        (middle,) = s.runs["range-place"].values["middle"]
        w, c = s.window, s.curves[0]
        assert -60 <= middle <= 900 and w.mid == middle and w.width == 100
        assert c.T[0] == round(middle - 50, 1) and c.T[-1] == pytest.approx(c.T[0] + 100, abs=1e-9)
        (ev,), (ev0,) = c.events, base.curves[0].events
        move = middle - base.window.mid
        assert ev.center == pytest.approx(ev0.center + move, abs=1e-9)
        for q in ("height", "width_K", "skew", "offset", "slope", "bow", "noise_sd"):
            assert ev.p[q] == ev0.p[q]
        for q in ("onset_C", "peak_C", "tg_C"):  # the fine grids start on round 0.1 °C: within its 0.01 K
            if ev0.truth[q] is not None:
                assert ev.truth[q] == pytest.approx(ev0.truth[q] + move, abs=0.011)
        if ev0.truth["dH"] is not None:
            assert ev.truth["dH"] == pytest.approx(ev0.truth["dH"], rel=1e-4)
        assert np.array_equal(c.noise_values, base.curves[0].noise_values)


def test_several_events_are_placed_in_the_window():
    cfg = cfg_with([-60, 900], "event-number", "curve-count").set("event-number", count=[2, 5]) \
        .set("curve-count", count=[1, 3])
    for seed in range(10):
        s = make_plot(cfg, seed)
        w, r = s.window, s.rules
        assert w.mid == s.runs["range-place"].values["middle"][0]
        for c in s.curves:
            for ev in c.events:
                left, right = ev.reach(w.width, r.reach_level)
                assert c.T[0] + r.margin_K - 1e-9 <= ev.center - left and ev.center + right <= c.T[-1] - r.margin_K + 1e-9


def test_with_range_width():
    cfg = cfg_with([-50, 900], "range-width").set("range-width", width=[30, 400])
    for seed in range(8):
        s = make_plot(cfg, seed)
        (width,), (middle,) = s.runs["range-width"].values["width"], s.runs["range-place"].values["middle"]
        assert s.window.width == width and s.window.mid == middle
        assert s.curves[0].T[0] == round(middle - width / 2, 1) > -273


def test_the_left_edge_and_the_axis_must_be_warmer_than_absolute_zero():
    s = make_plot(cfg_with(-218.1).set("base", units="K_Wg"), 3)
    assert s.window.start == -268.1 and s.curves[0].x[0] == pytest.approx(5.05)
    assert min(s.geometry["xlim"]) == pytest.approx(0.05)  # the axis reaches 5 % of the window below its start
    with pytest.raises(PlotFailed, match="range-place: the temperature axis starts at -273.2 °C, below 0 K"):
        make_plot(cfg_with(-218.2).set("base", units="C_mW"), 3)
    with pytest.raises(PlotFailed, match="range-place: the window starts at -273 °C, not warmer than -273 °C"):
        make_plot(cfg_with(-223), 3)
    narrow = cfg_with(-250, "range-width")
    assert make_plot(narrow.set("range-width", width=40), 3).window.start == -270
    with pytest.raises(PlotFailed, match="starts at -280 °C"):
        make_plot(narrow.set("range-width", width=60), 3)


def test_limits_and_warnings():
    for bad in ([-273, 0], [-300, 0], [10, 5], [float("inf"), 5]):
        with pytest.raises(ConfigError):
            cfg_with(bad)
    assert "a window may start at -300 °C and its axis at -305 °C" in cfg_with([-250, 0]).check()
    assert "WARNING" not in cfg_with([-218, 0]).check()
    assert "its axis at -274 °C" in cfg_with([-219, 0]).check()  # starts at -269 °C, its axis 5 K further
    width = cfg_with([-250, 0], "range-width").set("range-width", width=[30, 40])
    assert "WARNING" not in width.check()
    assert "WARNING" in width.set("range-width", p=0.5).check()  # some plots keep the 100 K window
    assert "WARNING" in width.set("range-width", width=[30, 60]).check()


def test_points_on_the_drawn_line():
    cfg = cfg_with([-60, 900], "event-number").set("base", noise="low").set("event-number", count=[1, 3])
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(8)) >= 8


def test_labels_follow_the_window(tmp_path):
    out = generate(cfg_with([-60, 900], "curve-count"), 8, 600, tmp_path / "set")
    rows = list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))
    records = {rec["seed"]: rec for rec in map(json.loads, open(out / "plots.jsonl", encoding="utf-8"))}
    for r in rows:
        rec = records[int(r["seed"])]
        assert float(r["T_start_C"]) == rec["window"]["start_C"] == round(rec["window"]["mid_C"] - 50, 1)
        t = float(r["peak_C"] or r["tg_C"])
        assert rec["window"]["start_C"] + 5 <= t <= rec["window"]["start_C"] + 95


def test_other_draws_stay():
    with with_test_mutators() as cfg:
        for seed in range(5):
            a = make_plot(cfg.only(["test-float"]), seed)
            b = make_plot(cfg.only(["test-float", "range-place"]), seed)
            assert a.runs["test-float"].values == b.runs["test-float"].values
            assert a.knobs == b.knobs and a.mass_mg == b.mass_mg
            assert np.array_equal(a.curves[0].noise_values, b.curves[0].noise_values)
