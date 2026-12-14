"""Interactions across the placement stack and per-event width budgets."""
import math
from copy import deepcopy
from functools import wraps

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from dscgen import load, make_plot, stages
from dscgen.rules import Rules

from .helpers_labels import label_rows


def _trace_placement(monkeypatch, calls):
    original = Rules.set

    def observe(rules, owner, name, value):
        if name != "place_vertically" or owner == "layout":
            return original(rules, owner, name, value)

        @wraps(value)
        def traced(scene):
            calls.append(("enter", owner))
            result = value(scene)
            calls.append(("exit", owner))
            return result
        return original(rules, owner, name, traced)

    monkeypatch.setattr(Rules, "set", observe)


def _placement_config(scales, share):
    return (load().only(["curve-count", "curve-spacing", "strips", "y-offset", "y-sign"])
            .set("base", event="melting", units="C_mW", convention="exo_up", style="plain")
            .set("curve-count", count=3)
            .set("curve-spacing", distance=0.8, scope="one for all", anchor="middle")
            .set("strips", scales=scales).set("y-offset", offset=share))


def _check_placement(scene, scales, share, calls):
    owners = ["curve-spacing", "strips", "y-offset", "y-sign"]
    expected = [("enter", k) for k in reversed(owners)] + [("exit", k) for k in owners]
    assert calls == expected, f"placement calls {calls}, expected {expected}"

    # Rebuild the chain from the recorded W/g arrays, without calling any of the installed maps.
    curves = scene.curves
    raw = np.array([c.noisy * c.mass_mg for c in curves])
    spans = np.ptp(raw, axis=1)
    centers = (raw.min(axis=1) + raw.max(axis=1)) / 2
    order, = scene.runs["curve-spacing"].values["order"]
    target = centers[order[0]] + np.argsort(order) * 0.8 * spans.max()
    offsets = target - centers
    levels, = scene.runs["strips"].values["levels"]
    if scales == "one scale":
        target = target[levels.index(0)] + np.array(levels) * 1.1 * spans.max()
        spans[:] = spans.max()
    placed = raw + (target - centers)[:, None]
    sign, = scene.runs["y-offset"].values["sign"]
    delta = sign * share * np.ptp(placed)
    rows = label_rows(scene)
    assert len(rows) == len(curves) == 3
    assert {r["curve"] for r in rows} == set(range(3))
    for row in rows:
        i = row["curve"]
        c = curves[i]
        assert c.shift == pytest.approx(offsets[i] / c.mass_mg, abs=1e-11)
        assert row["axis"] == c.axes_name == f"strip {levels[i]}"
        assert row["y_offset"] == pytest.approx(delta) and row["y_sign"] == -1
        drawn = -(placed[i] + delta)
        clean = -(c.clean * c.mass_mg + (target[i] - centers[i]) + delta)
        np.testing.assert_allclose(c.handle.get_ydata(), drawn, rtol=1e-12, atol=1e-10)
        np.testing.assert_allclose(c.y_clean, clean, rtol=1e-12, atol=1e-10)
        bottom = -(target[i] + delta) + 0.55 * spans[i]
        top = bottom - 1.1 * spans[i]
        assert (row["ylim0"], row["ylim1"]) == pytest.approx((bottom, top), abs=1e-9)
        peak = c.events[0].truth["peak_C"]
        y = np.interp(peak, c.T, clean)
        assert row["event_y"] == pytest.approx(y, abs=1e-9)
        # Interpolate within the inverted strip, then flip the figure's y direction in the raster.
        _, base, _, height = scene.geometry["axes"][c.axes_name]["pos"]
        expected_px = row["H"] * (1 - base - height * (y - bottom) / (top - bottom))
        assert row["peak_y"] == pytest.approx(expected_px, abs=1e-6)


@pytest.mark.parametrize("scales", ["one scale", "own scales"])
def test_nested_placement_calls_reach_the_drawn_lines_and_event_points(monkeypatch, scales):
    calls = []
    _trace_placement(monkeypatch, calls)
    scene = make_plot(_placement_config(scales, 0.35), 7)
    _check_placement(scene, scales, 0.35, calls)


def _step_config():
    return (load().only(["panels", "curve-count", "event-number", "step-width", "event-gap"])
            .set("base", event="glass_transition", style="plain")
            .set("panels", rows=1, cols=[1, 2]).set("curve-count", count=2)
            .set("event-number", count=[4, 8]).set("step-width", width=[0.1, 0.3])
            .set("event-gap", share=1))


def _trace_indices(monkeypatch, indices):
    original = stages.new_event

    def observe(scene, curve, j, *args):
        event = original(scene, curve, j, *args)
        indices[event] = j
        return event

    monkeypatch.setattr(stages, "new_event", observe)


def _check_widths(scene, indices):
    assert len(scene.panels) == 2
    reordered = False
    for p in scene.panels:
        prefix = [scene.seed, 11, p.panel, p.attempt] if p.panel else [scene.seed]
        constraints = p.rules.record()["constraints"]
        counts = [e for e in constraints if e["parameter"] == "count"]
        assert [e["scope"] for e in counts] == [dict(curve=i, counts=[4]) for i in range(2)]
        assert all(e["requested"] == [4, 8] and e["effective"] == [4, 4] for e in counts)
        limits = [e for e in constraints if e["parameter"] == "width_K"]
        assert len(limits) == 8
        by_event = {(e["scope"]["curve"], e["scope"]["event"]): e for e in limits}
        assert len(p.curves) == 2
        for c in p.curves:
            assert len(c.events) == c.count == 4
            rng = np.random.default_rng([*prefix, 12, c.index])
            quantiles = rng.uniform(size=4)
            rng.permutation(4)  # order for the feasibility check
            priority = rng.permutation(4)
            # At share 1, each bare step consumes exactly width * atanh(0.96) K.
            spare = 90 / math.atanh(0.96) - 4 * 10
            for rank, original in enumerate(priority):
                ev, = [e for e in c.events if indices[e] == original]
                reordered |= ev.index != original
                entry = by_event[c.index, ev.index]
                assert entry["owner"] == "step-width" and entry["requested"] == [10, 30]
                assert entry["scope"] == dict(curve=c.index, event=c.events.index(ev))
                assert entry["effective"] == pytest.approx([10, 10 + spare], abs=1e-10)
                width = 10 + quantiles[original] * spare
                assert ev.info["width-budget"]["rank"] == rank
                assert ev.p["width_K"] == pytest.approx(width, abs=1e-10)
                assert ev.info["step-width"]["width"][0] == pytest.approx(width / 100, abs=1e-12)
                spare -= width - 10
    assert reordered


def test_width_limits_follow_sorted_events_but_draws_keep_original_indices_across_panels(monkeypatch):
    cfg = _step_config()
    before = deepcopy(cfg.to_dict())
    indices = {}
    _trace_indices(monkeypatch, indices)
    scene = make_plot(cfg, 7)
    _check_widths(scene, indices)
    assert cfg.to_dict() == before


@pytest.mark.parametrize("turn, degrees, fixed", [
    pytest.param("top to bottom", 270, False, id="down-minimal"),
    pytest.param("top to bottom", 270, True, id="down-right"),
    pytest.param("horizontal", 0, True, id="horizontal"),
    pytest.param("bottom to top", 90, True, id="up"),
])
def test_zoom_y_titles_stay_outside_tick_numbers(turn, degrees, fixed):
    cfg = load().only(["y-title-turn", "zoom-panel"]).set("y-title-turn", turn=turn)
    if fixed:
        cfg = (cfg.set("base", style="plain", event="melting", baseline="curved",
                       units="C_mW", noise="low", convention="exo_up")
               .set("zoom-panel", side="right", length=3))
    scene = make_plot(cfg, 19)
    row, = label_rows(scene)
    assert row["axis"] == "main" and scene.geometry["axes"]["zoom"]["rows"] is False
    main = scene.curves[0].handle.axes
    fig = main.figure
    zoom, = [ax for ax in fig.axes if ax is not main]
    canvas = FigureCanvasAgg(fig)  # make_plot closes the original canvas
    original_dpi = fig.dpi
    try:
        for dpi in (original_dpi, scene.spec.dpi):
            fig.set_dpi(dpi)
            canvas.draw()
            renderer = canvas.get_renderer()
            for name, ax in (("main", main), ("zoom", zoom)):
                label = ax.yaxis.label
                assert label.get_visible() and label.get_text() == main.get_ylabel() != ""
                assert label.get_rotation() == degrees
                numbers = [t.label1.get_window_extent(renderer) for t in ax.yaxis.get_major_ticks()
                           if t.get_visible() and t.label1.get_visible() and t.label1.get_text()
                           and min(ax.get_ylim()) <= t.get_loc() <= max(ax.get_ylim())]
                assert numbers
                # The title must stay outside the number column even if the glyphs happen to miss.
                right = label.get_window_extent(renderer).x1
                left = min(box.x0 for box in numbers)
                assert right <= left, (name, dpi, turn, right, left)
    finally:
        fig.set_dpi(original_dpi)
