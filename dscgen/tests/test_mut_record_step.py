"""Item 27, record-step."""
import numpy as np
import pytest

from dscgen import ConfigError, PlotFailed, load, make_plot

from .helpers import with_test_mutators
from .test_points import check_scene


def cfg_with(step):
    return load().only(["record-step"]).set("record-step", step=step)


def test_spacing_is_the_share_of_the_narrowest_events_width():
    for seed in range(12):
        s = make_plot(cfg_with([0.1, 0.4]), seed)
        (share,) = s.runs["record-step"].values["step"]
        assert 0.1 <= share <= 0.4
        (c,) = s.curves
        assert c.events == c.drawn_events
        w = min(ev.p["width_K"] for ev in c.drawn_events)
        d = np.diff(c.T)
        assert np.allclose(d, share * w, rtol=1e-9, atol=0) and np.all(d > 0)
        assert c.T[0] == s.window.start and s.window.start + s.window.width - d[0] < c.T[-1] <= s.window.start + s.window.width
        assert c.info["record-step"]["spacing_K"] == [pytest.approx(share * w)]
        assert c.noisy.size == c.T.size == c.clean.size


def test_each_curve_draws_its_own_share_and_has_its_own_grid():
    with with_test_mutators() as cfg:
        cfg = cfg.only(["record-step", "event-number", "test-curves"]).set("test-curves", k=[3, 3])
        cfg = cfg.set("event-number", count=[2, 4]).set("record-step", step=[0.1, 0.5])
        for seed in range(4):
            s = make_plot(cfg, seed)
            shares = s.runs["record-step"].values["step"]
            assert len(shares) == 3 and len(set(shares)) == 3 and all(0.1 <= v <= 0.5 for v in shares)
            for c, share in zip(s.curves, shares):
                wmin = min(ev.p["width_K"] for ev in c.drawn_events)
                assert np.allclose(np.diff(c.T), share * wmin)


def test_grid_starts_where_the_recording_starts():
    with with_test_mutators() as cfg:
        cfg = cfg.only(["record-step", "test-curves", "test-direction"]).set("test-curves", k=[2, 2])
        cfg = cfg.set("record-step", step=[0.3, 0.3])
        for seed in range(4):
            s = make_plot(cfg, seed)
            heat, cool = s.curves
            start, end = s.window.start, s.window.start + s.window.width
            assert cool.direction == "cooling" and heat.direction == "heating"
            assert heat.T[0] == start and end - np.diff(heat.T)[0] < heat.T[-1] <= end
            assert cool.T[-1] == end and start <= cool.T[0] < start + np.diff(cool.T)[0]
            assert np.all(np.diff(cool.T) > 0) and np.allclose(np.diff(cool.T), np.diff(cool.T)[0])


def test_right_answers_are_the_continuous_curves():
    for seed in range(12):
        base, s = make_plot(load(), seed), make_plot(cfg_with([0.3, 0.5]), seed)
        (cb,), (c,) = base.curves, s.curves
        assert c.T.size < cb.T.size and np.array_equal(c.fine, cb.fine)
        assert c.drawn_events[0].truth == cb.drawn_events[0].truth
        assert np.array_equal(c.clean, c.baseline_at(c.T) + c.events_at(c.T))


def test_the_labelled_point_is_on_the_polyline_at_the_true_temperature():
    for seed in range(12):
        s = make_plot(cfg_with([0.4, 0.5]), seed)
        (c,) = s.curves
        (ev,) = c.drawn_events
        top = "tg" if ev.is_step else "peak"
        x, y = ev.plot_points[top]
        t = ev.truth["tg_C" if ev.is_step else "peak_C"]
        assert x == s.units.x(t)
        assert y == pytest.approx(np.interp(t, c.T, c.y_map(c.clean)))  # on the drawn polyline of the clean curve
        i = np.searchsorted(c.T, t)
        if 0 < i < c.T.size:  # between its two neighbours: a straight line
            xs, ys = s.units.x(c.T[i - 1:i + 1]), c.y_map(c.clean)[i - 1:i + 1]
            assert y == pytest.approx(np.interp(x, xs, ys))


def test_points_are_on_the_drawn_line():
    cfg = cfg_with([0.05, 0.5]).set("base", noise="low")
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(15)) == 15


def test_a_curve_with_no_drawn_event_uses_the_width_of_the_event_drawn_for_the_sizes():
    cfg = load().only(["record-step", "event-number"]).set("event-number", count=[0, 1]).set("record-step",
                                                                                          step=[0.3, 0.3])
    empty = [seed for seed in range(20) if not make_plot(cfg, seed).curves[0].drawn_events]
    assert empty
    for seed in empty[:3]:
        (c,) = make_plot(cfg, seed).curves
        (ev,) = c.events
        assert not ev.drawn and np.allclose(np.diff(c.T), 0.3 * ev.p["width_K"])


def test_edges_of_the_limits():
    s = make_plot(cfg_with([0.5, 0.5]), 3)  # the coarsest allowed: half the narrowest event
    assert np.allclose(np.diff(s.curves[0].T), 0.5 * s.curves[0].drawn_events[0].p["width_K"])
    for bad in ([0, 0.3], [0.1, 0.51], [0.4, 0.1], [-0.1, 0.2]):
        with pytest.raises(ConfigError):
            cfg_with(bad)
    with pytest.raises(PlotFailed):  # 100 K in steps of 1e-9 of a width: not a recording
        make_plot(cfg_with([1e-9, 1e-9]), 3)
