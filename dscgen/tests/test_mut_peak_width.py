"""Item 9, peak-width."""
import numpy as np
import pytest

from dscgen import ConfigError, PlotFailed, load, make_plot
from dscgen._bench import generator
from dscgen.mutators.peak_width import WIDEST
from dscgen.scene import Event

from .test_points import check_scene

WINDOW_K = generator.WINDOW_K  # the base window, 100 K


def cfg_with(width, *others):
    return load().only(["peak-width", *others]).set("peak-width", width=width)


def half_height_width(ev, step=0.001):
    """Width at half height of the event's profile, measured on a fine grid around its center."""
    x = np.arange(-60, 60, step)
    size = np.abs(ev.profile(ev.center + x)) / ev.height
    above = np.flatnonzero(size >= 0.5)
    i, j = above[0], above[-1]
    left = x[i - 1] + (0.5 - size[i - 1]) / (size[i] - size[i - 1]) * step
    right = x[j] + (size[j] - 0.5) / (size[j] - size[j + 1]) * step
    return right - left


def test_the_width_at_half_height_is_the_drawn_share_of_the_window():
    cfg = cfg_with([0.03, 0.25], "event-number").set("event-number", count=[1, 3])
    peaks = 0
    for seed in range(12):
        s = make_plot(cfg, seed)
        for c in s.curves:
            for ev in c.drawn_events:
                if ev.is_step:
                    assert 3 <= ev.p["width_K"] <= 10 and "peak-width" not in ev.info  # steps keep the base width
                    continue
                (share,) = ev.info["peak-width"]["width"]
                assert 0.03 <= share <= 0.25 and ev.p["width_K"] == share * WINDOW_K  # item 30 scales it to its window
                assert half_height_width(ev) == pytest.approx(share * WINDOW_K, rel=1e-3)
                peaks += 1
    assert peaks > 10


def test_the_bend_follows_the_new_width():
    cfg = cfg_with([0.05, 0.3]).set("base", baseline="curved", event=["melting", "crystallization"])
    for seed in range(10):
        (ev,) = make_plot(cfg, seed).curves[0].events
        factor = min(1, (10 / ev.p["width_K"]) ** 2)  # generator.draw_params' rule for the new width
        assert 0.05 * factor <= abs(ev.p["bow"]) / ev.height <= 0.15 * factor + 1e-12


def test_a_lone_peak_lies_whole_inside_the_window():
    cfg = cfg_with([0.3, 0.36]).set("base", event=["melting", "crystallization"])
    for seed in range(8):
        s = make_plot(cfg, seed)
        w, r = s.window, s.rules
        (ev,) = s.curves[0].events
        left, right = ev.reach(w.width, r.reach_level)
        assert ev.center - left >= w.mid - w.width / 2 + r.margin_K - 1e-9
        assert ev.center + right <= w.mid + w.width / 2 - r.margin_K + 1e-9


def test_steps_alone_keep_the_base_plot():
    steps = load().set("base", event="glass_transition")
    for seed in range(3):
        assert make_plot(steps.only(["peak-width"]), seed).output == make_plot(steps, seed).output


def test_peaks_that_never_fit_fail_the_plot(monkeypatch):
    monkeypatch.setattr("dscgen.stages.MAX_TRIES", 20)  # a peak 60 K wide at half height reaches over 140 K
    with pytest.raises(PlotFailed, match="did not fit"):
        make_plot(cfg_with([0.6, 0.9]).set("base", event="melting"), 1)


def test_a_width_that_never_fits_is_warned():
    gaussian = Event({"event": "melting", "event_C": 0.0, "width_K": WIDEST * WINDOW_K, "skew": 0.0, "height": 1.0})
    assert sum(gaussian.reach(WINDOW_K, 0.02)) == pytest.approx(WINDOW_K - 2 * 5)  # just fits between the margins
    assert "WARNING" not in cfg_with([0.008, 0.378]).check()
    words = "a Gaussian peak wider than 0.379 of the window does not fit"
    assert f"width A = 0.38: {words}" in cfg_with([0.38, 0.5]).check()
    assert f"width B = 0.4: {words}" in cfg_with([0.1, 0.4]).check()


def test_narrowest_and_widest_peaks_keep_their_right_answers():
    for width in (0.005, 0.37):
        cfg = cfg_with(width).set("base", event=["melting", "crystallization"])
        for seed in range(3):
            (ev,) = make_plot(cfg, seed).curves[0].events
            assert abs(ev.truth["peak_C"] - ev.center) <= 0.005 + 1e-9  # the top, on the 0.01 K grid
            assert ev.truth["onset_C"] < ev.truth["peak_C"]


def test_points_are_on_the_drawn_lines():
    cfg = cfg_with([0.008, 0.28], "event-number", "curve-count").set("base", noise="low")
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
