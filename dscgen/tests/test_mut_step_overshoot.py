"""Item 10, step-overshoot; and items 6 to 10 together."""
import numpy as np
import pytest

from dscgen import MUTATORS, ConfigError, PlotFailed, load, make_plot
from dscgen.mutator import Mutator
from dscgen.mutators.step_overshoot import TAG
from dscgen.mutators.step_width import widest
from dscgen.scene import Event

from .test_points import check_scene

STEPS = load().set("base", event="glass_transition")
MINE = ["peak-width", "step-width", "peak-skew", "peak-foot-left", "step-overshoot"]
X = np.arange(-80_000, 80_001) * 0.001  # K from an event's center
WIDE = dict(height=[0.5, 2], place=[1, 1.5], width=[1, 2])  # bells that reach far right of their steps
LOW = dict(height=[0.01, 0.06], place=[0.5, 1.5], width=[0.2, 2])  # bells that partly fill the step's tail


def cfg_with(base=STEPS, **values):
    return base.only(["step-overshoot"]).set("step-overshoot", **values)


def bell_of(line, ev):
    (part,) = [p for p in line.baseline_parts if getattr(p, TAG, None) is ev]
    return part


def span(line, ev, level):
    """Where the event, with its bell if it has one, is off its levels by more than `level` of its height, measured on
    a 0.001 K grid: (first, last) temperature."""
    T = ev.center + X
    size = np.abs(ev.profile(T)) / ev.height
    if ev.is_step:
        bells = [p for p in line.baseline_parts if getattr(p, TAG, None) is ev]
        size = size + sum(p(T) for p in bells) / (ev.sign * ev.height)
        moving = (size > level) & (np.abs(size - 1) > level)
    else:
        moving = size > level
    return T[moving][0], T[moving][-1]


def test_the_bell_has_the_drawn_height_place_and_width():
    for seed in range(6):
        s = make_plot(cfg_with(height=[0.2, 3], place=[0.5, 1.5], width=[0.2, 2]), seed)
        (c,) = s.curves
        (ev,) = c.events
        (rho,), (theta1,), (theta2,) = (ev.info["step-overshoot"][k] for k in ("height", "place", "width"))
        w, h = ev.p["width_K"], ev.height
        bell = bell_of(c, ev)(ev.center + X)
        top = int(np.argmax(np.abs(bell)))
        above = X[np.abs(bell) >= np.abs(bell[top]) / 2]
        assert bell[top] / h == pytest.approx(ev.sign * rho, rel=1e-5)    # in the step's direction
        assert X[top] / w == pytest.approx(theta1, abs=0.001 / w)        # right of the midpoint
        assert (above[-1] - above[0]) / w == pytest.approx(theta2, abs=0.002 / w)
        drawn = c.clean - c.baseline_parts[0](c.T) - ev.profile(c.T)     # the curve less its baseline and step
        assert np.allclose(drawn, bell_of(c, ev)(c.T), rtol=0, atol=1e-12)
        # Tg is the step's alone: halfway between its levels at the window's start (0) and end (`end`)
        end = 0.5 * (1 + np.tanh(2 * (c.fine[-1] - ev.center) / w))
        assert abs(ev.truth["tg_C"] - (ev.center + w / 2 * np.arctanh(end - 1))) < 1e-3


def test_placement_keeps_the_bell_inside_the_margins_and_off_neighbours():
    plots = []
    for bells in (WIDE, LOW):
        cfg = load().only(["step-overshoot", "event-number"]).set("step-overshoot", **bells)
        cfg = cfg.set("event-number", count=[2, 4]).set("base", event="glass_transition")
        plots += [make_plot(cfg, seed) for seed in range(5)] + [make_plot(cfg_with(**bells), seed) for seed in range(3)]
    for s in plots:
        w, r = s.window, s.rules
        (c,) = s.curves
        spans = [span(c, ev, r.reach_level) for ev in c.events]
        for ev, (a, b) in zip(c.events, spans):
            left, right = ev.reach(w.width, r.reach_level)  # the reach counts the bell
            assert ev.center - left == pytest.approx(a, abs=0.01) and ev.center + right == pytest.approx(b, abs=0.01)
        assert spans[0][0] >= w.start + r.margin_K - 0.01
        assert spans[-1][1] <= w.start + w.width - r.margin_K + 0.01
        assert all(a[1] <= b[0] + 0.01 for a, b in zip(spans, spans[1:]))


def test_a_reshaped_step_gets_the_same_reach_from_its_own_shape():
    """A step reshaped before this mutator (here by a stretch of 1, the same profile) has its reach with the bell found
    on the shape it has, to the same numbers as the generator's step."""
    def stretch_by_one(scene, m):
        def drawn(scene, curve, ev, j):
            old = ev.shape
            ev.wrap_shape(lambda T, e: old(e.center + (T - e.center) / 1.0, e), lambda lr: lr)
        scene.on("event_drawn", drawn)

    cfg = cfg_with(**WIDE)
    MUTATORS["test-prewrap"] = Mutator(9100, "test-prewrap", "events", {}, stretch_by_one, order=9.9)
    try:
        wrapped = cfg.update({"mutators": {"test-prewrap": {"on": True, "p": 1}}})
        for seed in range(3):
            (a,), (b,) = make_plot(cfg, seed).curves[0].events, make_plot(wrapped, seed).curves[0].events
            for level in (0.02, 0.3):
                assert np.allclose(b.reach(100, level), a.reach(100, level), rtol=0, atol=1e-9)
    finally:
        MUTATORS.pop("test-prewrap")


def test_only_steps_on_heating_curves_get_a_bell():
    peaks = load().set("base", event=["melting", "crystallization"])
    for seed in range(3):
        assert make_plot(cfg_with(peaks), seed).output == make_plot(peaks, seed).output
    cfg = load().only(["step-overshoot", "event-number", "curve-count", "cooling"]).set("event-number", count=[2, 4])
    cfg = cfg.set("curve-count", count=[2, 3]).set("cooling", scope="per curve")
    steps = cooled = 0
    for seed in range(8):
        try:
            s = make_plot(cfg, seed)
        except PlotFailed:
            continue
        for c in s.curves:
            on = [ev for ev in c.drawn_events if "step-overshoot" in ev.info]
            heating_steps = [ev for ev in c.drawn_events if ev.is_step and c.direction == "heating"]
            assert on == heating_steps and [getattr(p, TAG) for p in c.baseline_parts[1:]] == on
            steps += len(on)
            cooled += c.direction == "cooling" and any(ev.is_step for ev in c.drawn_events)
    assert steps > 3 and cooled > 0


def test_branches_get_no_bell():
    """A stand-in return loop: each curve gets a heating and a cooling branch with copies of its events. Only the
    curve itself, the original recording, has bells; its branches copy its baseline parts but lose the bells."""
    def loop(scene, m):
        for c in scene.curves:
            for direction in ("heating", "cooling"):
                c.add_branch(direction, [Event(dict(ev.p)) for ev in c.events])

    cfg = cfg_with(**WIDE)
    MUTATORS["test-loop"] = Mutator(9101, "test-loop", "curve", {}, loop)
    try:
        cfg = cfg.update({"mutators": {"test-loop": {"on": True, "p": 1}}})
        for seed in range(3):
            (c,) = make_plot(cfg, seed).curves
            (ev,) = c.events
            assert [getattr(p, TAG, None) for p in c.baseline_parts] == [None, ev]
            for b in c.branches:
                assert len(b.baseline_parts) == 1 and getattr(b.baseline_parts[0], TAG, None) is None
                (bev,) = b.events
                assert np.allclose(b.clean, b.baseline_parts[0](b.T) + bev.profile(b.T), rtol=0, atol=1e-12)
    finally:
        MUTATORS.pop("test-loop")


def test_the_widest_furthest_and_highest_bells():
    for seed in range(3):
        s = make_plot(cfg_with(height=5, place=1.5, width=2), seed)
        (c,) = s.curves
        (ev,) = c.events
        drawn = c.clean - c.baseline_parts[0](c.T) - ev.profile(c.T)
        top = int(np.argmax(np.abs(drawn)))
        assert abs(c.T[top] - (ev.center + 1.5 * ev.p["width_K"])) <= 0.05
        assert span(c, ev, s.rules.reach_level)[1] <= s.window.start + s.window.width - s.rules.margin_K + 0.01


def test_points_are_on_the_drawn_lines():
    cfg = load().only(["step-overshoot", "event-number", "curve-count"]).set("base", noise="low")
    cfg = cfg.set("event-number", count=[1, 3]).set("curve-count", count=[1, 3])
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(8)) > 8


def test_step_width_counts_the_bell(monkeypatch):
    cfg = load().only(["step-width", "step-overshoot"])
    assert "WARNING" not in cfg.set("step-width", width=[0.015, 0.2]).check()  # the protocol's numbers fit
    text = cfg.set("step-width", width=[0.015, 0.35]).check()
    assert "width B = 0.35: a step with step-overshoot's biggest bell (height 1.3, width 1) wider than 0.290" in text
    limit = widest(cfg)[0]  # a lone step that wide with that bell (top at 0.9 widths) just fits
    monkeypatch.setattr("dscgen.stages.MAX_TRIES", 20)
    lone = STEPS.only(["step-width", "step-overshoot"]).set("step-overshoot", height=1.3, place=0.9, width=1)
    make_plot(lone.set("step-width", width=limit * 0.999), 1)
    with pytest.raises(PlotFailed):
        make_plot(lone.set("step-width", width=limit * 1.001), 1)


def test_limits():
    for bad in (dict(height=0), dict(height=[2, 1]), dict(place=0.4), dict(place=[1, 1.6]), dict(width=0),
                dict(width=2.1), dict(width=[1, 0.5])):
        with pytest.raises(ConfigError):
            cfg_with(**bad)


def test_items_6_to_10_together(monkeypatch):
    """With every mutator of items 6 to 10 on, and several events and curves: plots are made or fail by PlotFailed
    only, and their points lie on the drawn lines."""
    monkeypatch.setattr("dscgen.stages.MAX_TRIES", 500)  # long feet and wide events rarely fit; keep failures short
    cfg = load().only([*MINE, "event-number", "curve-count"]).set("base", noise="low")
    cfg = cfg.set("event-number", count=[1, 2]).set("curve-count", count=[1, 3])
    made = 0
    for seed in range(12):
        try:
            s = make_plot(cfg, seed)
        except PlotFailed:
            continue
        made += 1
        assert check_scene(s) > 0
        for c in s.curves:
            for ev in c.drawn_events:
                keys = {"step-width", "step-overshoot"} if ev.is_step else {"peak-width", "peak-skew", "peak-foot-left"}
                if "width-budget" in ev.info:
                    keys.add("width-budget")
                    budget = ev.info["width-budget"]
                    assert budget["source"] == ("step-width" if ev.is_step else "peak-width")
                    assert budget["allowed_K"][0] <= ev.p["width_K"] == budget["width_K"] <= budget["allowed_K"][1]
                assert set(ev.info) == keys
    assert made >= 6
