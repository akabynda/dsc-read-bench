"""Item 11, peak-skew."""
import numpy as np
import pytest

from dscgen import ConfigError, PlotFailed, load, make_plot, shapes
from dscgen.mutators.peak_skew import fall_to, half_height_parts, unit_slope
from dscgen.scene import Event

from .test_points import check_scene

STEP = 0.001
X = np.arange(-60_000, 60_001) * STEP  # K from the event's center, 0 included


def cfg_with(share, *others):
    return load().only(["peak-skew", *others]).set("peak-skew", share=share)


def halves(ev):
    """(before, after): how far the profile reaches at half its height before and after its center, by linear
    interpolation on a 0.001 K grid; and whether the center is the top, of height 1. A skewed generator peak has its
    top at the 0.001 K grid point of its unit shape nearest the true one, so the true top may be a hair higher."""
    size = np.abs(ev.profile(ev.center + X)) / ev.height
    above = np.flatnonzero(size >= 0.5)
    i, j = above[0], above[-1]
    left = X[i - 1] + (0.5 - size[i - 1]) / (size[i] - size[i - 1]) * STEP
    right = X[j] + (size[j] - 0.5) / (size[j] - size[j + 1]) * STEP
    top = abs(size[X.size // 2] - 1) < 1e-12 and size.max() < 1 + 1e-6 and abs(X[np.argmax(size)]) <= 2 * STEP
    return -left, right, top


def fine_reach(ev, level=0.02):
    moving = np.abs(ev.profile(ev.center + X)) / ev.height > level
    return float(-X[moving][0]), float(X[moving][-1])


def test_the_part_before_the_top_is_the_drawn_share():
    cfg = cfg_with([0.1, 0.9], "event-number").set("event-number", count=[1, 3])
    skewed = gaussian = 0
    for seed in range(10):
        s = make_plot(cfg, seed)
        for c in s.curves:
            for ev in c.drawn_events:
                if ev.is_step:
                    assert "peak-skew" not in ev.info
                    continue
                (share,) = ev.info["peak-skew"]["share"]
                before, after, top = halves(ev)
                old_before, old_after, _ = halves(Event(dict(ev.p)))  # the generator's peak
                assert before / (before + after) == pytest.approx(share, rel=1e-5)
                assert before + after == pytest.approx(old_before + old_after, rel=1e-6) and top  # width, top stay
                assert abs(ev.truth["peak_C"] - ev.center) <= 0.01  # the highest point of the 0.01 K grid
                skewed, gaussian = skewed + (ev.p["skew"] > 0), gaussian + (ev.p["skew"] == 0)
    assert skewed > 2 and gaussian > 2


def test_the_reach_is_the_profiles_and_events_keep_their_places():
    cfg = cfg_with([0.05, 0.95], "event-number").set("event-number", count=[3, 5])
    cfg = cfg.set("base", event=["melting", "crystallization"])
    for seed in range(6):
        s = make_plot(cfg, seed)
        w, r = s.window, s.rules
        spans = []
        for ev in s.curves[0].events:
            assert np.allclose(ev.reach(w.width, r.reach_level), fine_reach(ev), atol=0.01)
            left, right = fine_reach(ev)
            spans.append((ev.center - left, ev.center + right))
        assert spans[0][0] >= w.mid - w.width / 2 + r.margin_K - 0.01
        assert spans[-1][1] <= w.mid + w.width / 2 - r.margin_K + 0.01
        assert all(a[1] <= b[0] + 0.01 for a, b in zip(spans, spans[1:]))


def test_a_cliff_on_either_side_keeps_the_right_answers():
    for share in (0.01, 0.99):
        cfg = cfg_with(share).set("base", event=["melting", "crystallization"])
        for seed in range(3):
            (ev,) = make_plot(cfg, seed).curves[0].events
            before, after, top = halves(ev)
            assert before / (before + after) == pytest.approx(share, rel=2e-3) and top
            assert abs(ev.truth["peak_C"] - ev.center) <= 0.01
            assert ev.truth["onset_C"] <= ev.truth["peak_C"]


def test_a_lone_peak_lies_whole_inside_the_window():
    for share in (0.02, 0.98):  # one slope 49 times its part: it reaches far
        cfg = cfg_with(share).set("base", event=["melting", "crystallization"])
        for seed in range(6):
            s = make_plot(cfg, seed)
            w, r = s.window, s.rules
            (ev,) = s.curves[0].events
            left, right = fine_reach(ev)
            assert ev.center - left >= w.mid - w.width / 2 + r.margin_K - 0.01
            assert ev.center + right <= w.mid + w.width / 2 - r.margin_K + 0.01


def test_the_parts_of_the_width_are_the_exact_half_height_points():
    rng = np.random.default_rng(3)
    for k in np.concatenate([[0.3, 1.0, 0.05, 3.0], rng.uniform(0.3, 1.0, 60)]):
        k = float(k)
        before, after = half_height_parts(k)
        assert shapes.peak_shape(np.array([-before, after]) * 10.0, 0.0, 10.0, k) == pytest.approx(0.5, abs=1e-12)
        unit = shapes.unit_peak(k)  # the same parts on its measuring grid, 0.001 of the unit shape
        assert abs(before - unit.before) * unit.width <= 0.001 and abs(after - unit.after) * unit.width <= 0.001
        t = np.linspace(-3, 6, 37)
        assert unit_slope(k)(t) == pytest.approx(shapes.peak_shape(t, 0.0, 1.0, k), rel=1e-12)
    assert half_height_parts(0.0) == (0.5, 0.5)
    assert unit_slope(0.0)(np.array([-0.5, 0.0, 0.5])) == pytest.approx([0.5, 1, 0.5], abs=1e-15)


def test_fall_to_finds_several_roots_at_once():
    k = np.array([1.0, 2.0, 4.0, 8.0])
    x = fall_to(lambda x: np.exp(-x / k), [0.5, 0.3, 0.02, 0.9], [1, 1, 1, 1])  # e^(−x/k) = level: x = k ln(1/level)
    assert x == pytest.approx(k * np.log(1 / np.array([0.5, 0.3, 0.02, 0.9])), rel=1e-12)


def test_steps_alone_keep_the_base_plot():
    steps = load().set("base", event="glass_transition")
    for seed in range(3):
        assert make_plot(steps.only(["peak-skew"]), seed).output == make_plot(steps, seed).output


def test_points_are_on_the_drawn_lines():
    cfg = cfg_with([0.15, 0.85], "event-number", "curve-count").set("base", noise="low")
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
    for bad in (0, 1, [0, 0.5], [0.5, 1], [0.7, 0.3], 1.5):
        with pytest.raises(ConfigError):
            cfg_with(bad)
