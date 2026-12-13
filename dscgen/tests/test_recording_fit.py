"""The last sample, in recording order, must cover the entire 2% event extent."""
import math

import numpy as np
import pytest

from dscgen import PlotFailed, load, make_plot


def step_cfg(width=0.36, step=0.47):
    return (load().only(["step-width", "record-step"]).set("base", event="glass_transition")
            .set("step-width", width=width).set("record-step", step=step))


def check_steps(s):
    c, = s.curves
    for line in c.lines:
        np.testing.assert_array_equal(line.T, c.T)
        for ev in line.drawn_events:
            low, high = abs(ev.profile(line.T[[0, -1]])) / ev.height
            assert low <= 0.02 + 1e-12 and high >= 0.98 - 1e-12, (low, high)
            half = math.atanh(0.96) * ev.p["width_K"] / 2
            assert ev.center - half >= s.window.start + s.rules.margin_K - 1e-10
            assert ev.center + half <= s.window.start + s.window.width - s.rules.margin_K + 1e-10


def test_last_uniform_sample_reaches_step_end():
    s = make_plot(step_cfg(), 3)
    c, = s.curves
    np.testing.assert_allclose(c.T, s.window.start + 16.92 * np.arange(6))
    check_steps(s)
    assert s.runs["record-step"].values["step"] == [0.47]
    assert any(e["owner"] == "record-step" and e["parameter"] == "center_C"
               for e in s.rules.record()["constraints"])


@pytest.mark.parametrize("direction", ["heating", "cooling"])
def test_shared_grid_after_cut_and_return(direction):
    cfg = (step_cfg().set("cooling", on=True, direction=direction)
           .set("return-loop", on=True, shift=0.5).set("curve-left-end", on=True, shift=1))
    for seed in (0, 3):
        s = make_plot(cfg, seed)
        check_steps(s)
        np.testing.assert_allclose(np.diff(s.curves[0].T), 16.92)


def test_step_interval_can_reach_another_whole_number_of_intervals():
    # 0.46 * 45 gives only four full intervals. Five fit a little below that share.
    s = make_plot(step_cfg(0.45, [0.43, 0.5]), 2)
    check_steps(s)
    step, = s.runs["record-step"].values["step"]
    assert 0.43 <= step <= 100 / 225
    np.testing.assert_allclose(np.diff(s.curves[0].T), 45 * step)
    with pytest.raises(PlotFailed, match="record-step.*curve 0.*recorded"):
        make_plot(step_cfg(0.45, 0.46), 2)


def test_multiple_steps_keep_order_separation_and_zero_margin():
    cfg = (step_cfg(0.25, 0.45).set("event-number", on=True, count=2)
           .set("event-gap", on=True, share=0.8).set("event-shift", on=True))
    for seed in (0, 2, 3):
        s = make_plot(cfg, seed)
        check_steps(s)
        first, last = s.curves[0].drawn_events
        assert last.center - first.center >= 0.8 * 25 * math.atanh(0.96)
        assert s.rules.margin_K == 0


def test_disjoint_step_intervals_keep_both_sides_of_the_gap_available():
    from dscgen.recording import covering_step
    # Six complete steps in [0.4, 5/12], five in [0.475, 0.5]. The lengths are in the ratio 2:3.
    low, high = 5 / 12, 0.475
    for q, expected in ((0.2, (0.4, low)), (0.7, (high, 0.5))):
        x, band = covering_step(100, 40, (0.4, 0.5), low + (high - low) * q, 95, 0)
        assert band == pytest.approx(expected)
        assert expected[0] <= x <= expected[1]
        assert math.floor(100 / (x * 40)) * x * 40 >= 95


@pytest.mark.parametrize("direction", ["heating", "cooling"])
def test_shared_peak_grid_covers_both_2_percent_tails(direction):
    cfg = (load().only(["event-shift", "peak-width", "return-loop", "cooling", "record-step", "curve-left-end"])
           .set("base", event="melting").set("peak-width", width=0.2).set("record-step", step=0.46)
           .set("cooling", direction=direction).set("curve-left-end", shift=1))
    for seed in (0, 3):
        s = make_plot(cfg, seed)
        for line in s.curves[0].lines:
            ev, = line.drawn_events
            assert abs(ev.profile(line.T[[0, -1]]) / ev.height).max() <= 0.02 + 1e-12


@pytest.mark.parametrize("direction, seed", [("heating", 56), ("heating", 136), ("cooling", 36),
                                              ("cooling", 45), ("cooling", 56), ("cooling", 93)])
def test_full_cut_keeps_the_first_sample_whose_actual_peak_tail_reaches_two_percent(direction, seed):
    cfg = (load().only(["peak-width", "event-number", "record-step", "event-shift", "curve-left-end", "cooling"])
           .set("base", event="melting").set("peak-width", width=[0.05, 0.15])
           .set("event-number", count=[1, 2]).set("curve-left-end", shift=1)
           .set("record-step", step=[0.01, 0.035]).set("cooling", direction=direction))
    s = make_plot(cfg, seed)
    c, = s.curves
    for ev in c.drawn_events:
        assert max(abs(ev.profile(c.T[[0, -1]])) / ev.height) <= 0.02
    d, = c.info["record-step"]["spacing_K"]
    np.testing.assert_allclose(np.diff(c.T), d)
    # The next inner sample on each side still carries at least one visible tail.
    for i in (1, -2):
        assert any(abs(ev.profile(c.T[[i]])[0]) / ev.height > 0.02 for ev in c.drawn_events)
