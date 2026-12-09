"""Item 10, step-width."""
import numpy as np
import pytest

from dscgen import ConfigError, PlotFailed, load, make_plot
from dscgen._bench import generator
from dscgen.mutators.step_width import WIDEST
from dscgen.scene import Event

from .test_points import check_scene

WINDOW_K = generator.WINDOW_K  # the base window, 100 K


def cfg_with(width, *others):
    return load().only(["step-width", *others]).set("step-width", width=width)


def tangent_width(ev, step=0.001):
    """Span of the tangent at the steepest point of the step's profile between its levels, 0 and the height."""
    T = ev.center + np.arange(-80, 80, step)
    size = np.abs(ev.profile(T)) / ev.height
    return 1 / np.gradient(size, T).max()


def test_the_tangent_width_is_the_drawn_share_of_the_window():
    cfg = cfg_with([0.02, 0.3], "event-number").set("event-number", count=[1, 3])
    steps = 0
    for seed in range(12):
        s = make_plot(cfg, seed)
        for c in s.curves:
            for ev in c.drawn_events:
                if not ev.is_step:
                    assert 2 <= ev.p["width_K"] <= 15 and "step-width" not in ev.info  # peaks keep the base width
                    continue
                (share,) = ev.info["step-width"]["width"]
                assert 0.02 <= share <= 0.3 and ev.p["width_K"] == share * WINDOW_K  # item 30 scales it to its window
                assert tangent_width(ev) == pytest.approx(share * WINDOW_K, rel=1e-4)
                steps += 1
    assert steps > 5


def test_a_lone_step_lies_whole_inside_the_window():
    cfg = cfg_with([0.35, 0.45]).set("base", event="glass_transition")
    for seed in range(8):
        s = make_plot(cfg, seed)
        w, r = s.window, s.rules
        (ev,) = s.curves[0].events
        left, right = ev.reach(w.width, r.reach_level)
        assert ev.center - left >= w.mid - w.width / 2 + r.margin_K - 1e-9
        assert ev.center + right <= w.mid + w.width / 2 - r.margin_K + 1e-9
        # Tg: halfway between the levels at the window's start (0) and end (`end`, short of 1 for a wide step)
        end = 0.5 * (1 + np.tanh(2 * (s.curves[0].fine[-1] - ev.center) / ev.p["width_K"]))
        want = ev.center + ev.p["width_K"] / 2 * np.arctanh(end - 1)
        assert abs(ev.truth["tg_C"] - want) < 1e-3


def test_peaks_alone_keep_the_base_plot():
    peaks = load().set("base", event=["melting", "crystallization"])
    for seed in range(3):
        assert make_plot(peaks.only(["step-width"]), seed).output == make_plot(peaks, seed).output


def test_steps_that_never_fit_fail_the_plot(monkeypatch):
    monkeypatch.setattr("dscgen.stages.MAX_TRIES", 20)  # a step 60 K wide reaches over 110 K
    with pytest.raises(PlotFailed, match="did not fit"):
        make_plot(cfg_with([0.6, 0.9]).set("base", event="glass_transition"), 1)


def test_a_width_that_never_fits_is_warned():
    step = Event({"event": "glass_transition", "event_C": 0.0, "width_K": WIDEST * WINDOW_K, "skew": None,
                  "height": 1.0})
    assert sum(step.reach(WINDOW_K, 0.02)) == pytest.approx(WINDOW_K - 2 * 5)  # just fits between the margins
    assert "WARNING" not in cfg_with([0.015, 0.46]).check()
    assert "width A = 0.47: a step wider than 0.463 of the window does not fit" in cfg_with([0.47, 0.6]).check()
    assert "width B = 0.5: a step wider than 0.463 of the window does not fit" in cfg_with([0.1, 0.5]).check()


def test_a_near_vertical_step_keeps_its_midpoint():
    cfg = cfg_with(0.001).set("base", event="glass_transition")  # 0.1 K, one recorded point apart
    for seed in range(3):
        (ev,) = make_plot(cfg, seed).curves[0].events
        assert abs(ev.truth["tg_C"] - ev.center) <= 0.01


def test_points_are_on_the_drawn_lines():
    cfg = cfg_with([0.015, 0.3], "event-number", "curve-count").set("base", noise="low")
    cfg = cfg.set("event-number", count=[1, 3]).set("curve-count", count=[1, 3])
    made = 0
    for seed in range(8):
        try:
            assert check_scene(make_plot(cfg, seed)) > 0
            made += 1
        except PlotFailed:
            pass
    assert made >= 6


def test_limits():
    for bad in (0, 1, [0, 0.2], [0.2, 1], [0.3, 0.2], -0.1):
        with pytest.raises(ConfigError):
            cfg_with(bad)
