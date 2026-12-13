"""Widths conditional on the space remaining for this curve, before choosing centers."""
import numpy as np
import pytest

from dscgen import PlotFailed, load, make_plot
from dscgen.labels import record
from dscgen.width_budget import width_cap


def _steps(count, share=None):
    keys = ["event-number", "step-width"] + (["event-gap"] if share else [])
    return (load().only(keys).set("base", event="glass_transition")
            .set("event-number", count=count).set("step-width", width=0.1).set("event-gap", share=share or 1))


def _limits(s, key):
    return [r["effective"] for r in record(s, "test.png")["rules"]["constraints"] if r["owner"] == key]


def _coarse_steps(count, width, share=None):
    return (_steps(count, share).set("step-width", width=width)
            .set("record-step", on=True, p=1, step=0.499))


@pytest.mark.parametrize("count,width,share", [
    ([1, 2], 0.225, None), (2, 0.225, [0.8, 1]), (1, [0.4, 0.46], None),
    (1, 0.225, None), (2, 0.225, 0.8), (1, 0.4, None),
])
def test_whole_grid_intervals_constrain_prior_draws(count, width, share):
    s = make_plot(_coarse_steps(count, width, share), 0)
    (c,) = s.curves
    if isinstance(count, list):
        assert c.count == 1 and _limits(s, "event-number") == [[1, 1]]
    else:
        assert c.count == count
    if isinstance(share, list):
        cap = (8 * 22.5 * 0.499 - 5) / (22.5 * np.arctanh(0.96)) - 1
        assert _limits(s, "event-gap")[0] == pytest.approx([0.8, cap])
        assert 0.8 <= c.info["event-gap"]["share"][0] <= cap
    elif share:
        assert c.info["event-gap"]["share"] == [share]
    for ev in c.drawn_events:
        if isinstance(width, list):
            assert 0.4 <= ev.info["step-width"]["width"][0] <= 1 / (5 * 0.499)
        else:
            assert ev.info["step-width"]["width"] == [width]
        left, right = np.abs(ev.profile(c.T[[0, -1]])) / ev.height
        assert left <= 0.02 + 1e-12 and right >= 0.98 - 1e-12


def test_coarse_grid_without_margin_can_fit_both_steps():
    s = make_plot(_coarse_steps([1, 2], 0.225).set("event-shift", on=True, p=1), 0)
    assert _limits(s, "event-number") == []
    assert s.curves[0].count == 2


def test_extra_narrow_peak_extends_the_recording_and_restores_a_feasible_count():
    # One 45 K step gives four 20.7 K intervals. Adding a 0.8 K peak brings the spacing down to 0.368 K.
    cfg = (_coarse_steps([1, 2], 0.45).set("base", event=["glass_transition", "melting"])
           .set("peak-width", on=True, p=1, width=0.008).set("record-step", step=0.46))
    s = make_plot(cfg, 2)
    assert _limits(s, "event-number") == [[2, 2]]
    assert [ev.p["width_K"] for ev in s.curves[0].events] == [45, 0.8]


def test_count_draw_reserves_the_full_minimum_step_at_both_ends():
    s = make_plot(_steps([1, 8]), 0)
    assert _limits(s, "event-number") == [[1, 4]]
    expected = np.random.default_rng([0, 100, 1]).integers(1, 5)
    assert s.runs["event-number"].values["count"] == [expected]
    assert len(s.curves[0].drawn_events) == expected


def test_share_draw_fits_five_fixed_steps_in_the_available_90_K():
    s = make_plot(_steps(5, [0.9, 1]), 0)
    (c,) = s.curves
    cap = (90 / (10 * np.arctanh(0.96)) - 1) / 4
    (limits,) = _limits(s, "event-gap")
    assert limits == pytest.approx([0.9, cap], abs=1e-14)
    (share,) = c.info["event-gap"]["share"]
    assert share == pytest.approx(np.random.default_rng([0, 100, 5]).uniform(0.9, cap), abs=1e-14)
    assert len(c.events) == 5 and all(ev.p["width_K"] == 10 for ev in c.events)
    assert min(np.diff([ev.center for ev in c.events])) >= share * 10 * np.arctanh(0.96)
    assert make_plot(_steps(5, 0.9), 0).curves[0].info["event-gap"]["share"] == [0.9]


def test_count_uses_only_selected_settings_in_the_scaled_window():
    cfg = (_steps([1, 8], [0.9, 1]).set("event-shift", on=True, p=0)
           .set("event-gap", p=0).set("range-width", on=True, p=1, width=170))
    assert _limits(make_plot(cfg, 0), "event-number") == [[1, 4]]
    for key in ("event-gap", "event-shift"):
        assert _limits(make_plot(cfg.set(key, p=1), 0), "event-number") == [[1, 5]]
    assert _limits(make_plot(cfg.set("step-width", p=0), 0), "event-number") == []


def test_count_reserves_fixed_bells_on_heating_only():
    cfg = (_steps([1, 8]).set("step-overshoot", on=True, p=1, height=1.3, place=0.9, width=1)
           .set("cooling", on=True, p=1, direction="heating"))
    assert _limits(make_plot(cfg, 0), "event-number") == [[1, 2]]
    assert _limits(make_plot(cfg.set("cooling", direction="cooling"), 0), "event-number") == [[1, 4]]


def test_share_boundary_uses_all_orders_and_actual_asymmetric_spans():
    from itertools import permutations
    from dscgen.mutators.event_gap import share_cap

    spans = [(5., 8.), (9., 1.), (3., 7.)]

    def fits(order, share):
        x, last = 0, 0
        for left, right in order:
            x = max(left, x + share * (last + left))
            if x + right > 20:
                return False
            last = right
        return True

    cap = share_cap(spans, 20, 0.01, 1)
    assert 0.01 < cap < 1
    assert any(fits(order, cap - 1e-10) for order in permutations(spans))
    assert not any(fits(order, cap + 1e-10) for order in permutations(spans))
    assert share_cap(spans, 20, cap + 1e-10, 1) is None


def test_seven_long_footed_events_fit_without_replacing_the_first_shapes(monkeypatch):
    monkeypatch.setattr("dscgen.stages.MAX_TRIES", 1)
    cfg = (load().only(["event-number", "curve-count", "peak-foot-left"])
           .set("event-number", count=[0, 8]).set("curve-count", count=15))
    s = make_plot(cfg, 400004736)
    assert len(s.curves) == 15 and sum(len(c.drawn_events) for c in s.curves) == 57
    c = s.curves[5]
    assert len(c.drawn_events) == 7
    assert sorted(ev.info["width-budget"]["rank"] for ev in c.events) == list(range(7))
    for c in s.curves:
        start, end = c.T[0] + 5, c.T[-1] - 5
        expected = np.random.default_rng([s.seed, 12, c.index]).uniform(size=c.count)
        for i, ev in enumerate(c.drawn_events):
            low, high = (3, 10) if ev.is_step else (2, 15)
            assert low <= ev.p["width_K"] <= high
            a, b = ev.reach(100, 0.02)
            assert ev.center - a >= start - 1e-10
            start = ev.center + b
            assert start <= end + 1e-10
            if "width-budget" in ev.info:
                lo, hi = ev.info["width-budget"]["allowed_K"]
                assert ev.p["width_K"] == lo + expected[i] * (hi - lo)
                # Directly sample the real profile on both sides, including the long feet.
                heights = np.abs(ev.profile(ev.center + np.array([-a, b]))) / ev.height
                assert max(abs(heights - [0, int(ev.is_step)])) <= 0.02 + 1e-10
    data = record(s, "test.png")
    restricted = 0
    for rule in data["rules"]["constraints"]:
        if rule["parameter"] == "width_K":
            scope = rule["scope"]
            ev = data["curves"][scope["curve"]]["events"][scope["event"]]
            assert rule["effective"] == ev["info"]["width-budget"]["allowed_K"]
            assert rule["effective"][0] < ev["width_K"] < rule["effective"][1] < rule["requested"][1]
            restricted += 1
    assert restricted >= 7


@pytest.mark.parametrize("event,key,interval", [
    ("melting", "peak-width", [0.008, 0.28]), ("glass_transition", "step-width", [0.015, 0.30])
])
def test_conditioned_width_keeps_scaled_share_bow_and_real_edges(event, key, interval):
    cfg = (load().only(["event-number", key, "range-width", "step-overshoot", "peak-skew", "peak-foot-left",
                        "return-loop"]).set("event-number", count=6).set("base", event=event, baseline="curved")
           .set(key, width=interval).set("return-loop", shift=0.99))
    first = make_plot(cfg.set("range-width", width=100), 7)
    scaled = make_plot(cfg.set("range-width", width=170), 7)
    for a, b in zip(first.curves[0].events, scaled.curves[0].events, strict=True):
        assert b.info["width-budget"]["source"] == key
        (share,) = b.info[key]["width"]
        assert interval[0] <= share <= interval[1]
        assert b.p["width_K"] == share * 100 * 1.7
        assert b.p["width_K"] == pytest.approx(a.p["width_K"] * 1.7, rel=1e-10)
        assert b.p["bow"] == pytest.approx(a.p["bow"], abs=1e-11)
        factor = 1 if b.is_step else min(1, (17 / b.p["width_K"]) ** 2)
        assert 0.05 <= abs(b.p["bow"]) / b.height / factor <= 0.15
    for line in scaled.curves[0].lines:
        edges = line.T[[0, -1]] + [8.5, -8.5]
        for ev in line.drawn_events:
            at_edges = abs(ev.profile(edges)) / ev.height
            assert max(abs(at_edges - [0, int(ev.is_step)])) <= 0.02 + 1e-10


@pytest.mark.parametrize("gap", [False, True])
def test_impossible_fixed_width_fails_before_any_redraw(monkeypatch, gap):
    def unexpected(*args):
        pytest.fail("the minimum alone exceeds the available space")
    monkeypatch.setattr("dscgen.stages.redraw_events", unexpected)
    monkeypatch.setattr("dscgen.mutators.event_gap.redraw_events", unexpected)
    keys = ["event-number", "step-width"] + (["event-gap"] if gap else [])
    cfg = (load().only(keys).set("event-number", count=5).set("base", event="glass_transition")
           .set("step-width", width=0.1).set("event-gap", share=1))
    with pytest.raises(PlotFailed, match=r"minimum widths need at least 97.29.*90 K available"):
        make_plot(cfg, 4)


@pytest.mark.parametrize("share", [0.1, 0.5, 1])
def test_cap_is_exact_for_two_asymmetric_neighbours(share):
    # Packed against the margins of [0, 20], the two neighbours have centers 3 and 18.
    cap = width_cap(2, 1, 3 + share * 4, 2 + share * 6, 20, share)
    for width in (cap - 1e-8, cap + 1e-8):
        first = max(2 * width, 3 + share * (4 + 2 * width))
        last = min(20 - width, 18 - share * (6 + width))
        assert (first <= last) == (width < cap)


def test_fixed_steps_also_reserve_the_two_outer_half_widths(monkeypatch):
    # Three bare steps, each 44.76 K long: δ·sum ≈ 80.56 K fits, but the outer ends need 98.46 K.
    def unexpected(*args):
        pytest.fail("the fixed steps have no alternate shape")
    monkeypatch.setattr("dscgen.mutators.event_gap.redraw_events", unexpected)
    cfg = (load().only(["event-number", "step-width", "event-gap"]).set("event-number", count=3)
           .set("step-width", width=0.23).set("base", event="glass_transition").set("event-gap", share=0.6))
    with pytest.raises(PlotFailed, match=r"minimum widths need at least 98.4.*90 K available"):
        make_plot(cfg, 4)


def test_fixed_peak_can_fit_even_when_the_table_overestimates_its_reach(monkeypatch):
    from dscgen.mutators import peak_foot_left
    from dscgen.shapes import foot_reach
    monkeypatch.setattr("dscgen.stages.MAX_TRIES", 1)
    span = foot_reach(0.12, 3.0, 0.02)
    width = 0.8999 / span
    # An overestimate inside the table's error budget puts the candidate just beyond the margin.
    monkeypatch.setattr(peak_foot_left, "tabulated_reach", lambda *args: (span * 1.001 / 2,) * 2)
    cfg = (load().only(["peak-foot-left", "peak-width"]).set("base", event="melting")
           .set("peak-foot-left", share=0.12, stretch=3).set("peak-width", width=width))
    (ev,) = make_plot(cfg, 400004736).curves[0].events
    assert ev.p["skew"] == 0 and ev.p["width_K"] == width * 100
    assert sum(ev.reach(100, 0.02)) == pytest.approx(89.99, abs=1e-8)
