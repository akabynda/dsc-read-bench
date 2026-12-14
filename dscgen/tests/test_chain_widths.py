"""Independent checks for the 2% event spans, with no placement or reach functions."""
import math

import numpy as np
import pytest
from scipy.optimize import bisect

from dscgen import PlotFailed, load, make_plot


def _crossings(ev):
    def edge(side):
        target = 0.98 if ev.is_step and side == 1 else 0.02

        def distance(delta):
            t = ev.center + side * delta
            return abs(ev.profile(np.array([t]))[0]) / ev.height - target

        return ev.center + side * bisect(distance, 0, 100, xtol=1e-12)

    return edge(-1), edge(1)


@pytest.mark.parametrize("direction", ["heating", "cooling"])
def test_profile_spans_reserve_all_pending_widths_in_priority_order(monkeypatch, direction):
    monkeypatch.setattr("dscgen.stages.MAX_TRIES", 1)
    seed = 400004736
    cfg = (load().only(["event-number", "peak-foot-left", "cooling"])
           .set("event-number", count=7).set("cooling", direction=direction))
    (curve,) = make_plot(cfg, seed).curves
    events = curve.drawn_events
    assert curve.direction == direction and len(events) == 7
    edges = np.array([_crossings(ev) for ev in events])
    # Profile roots to 1e-12 K, including the production refinement to 2e-12 K.
    # Allow for scaling both roots by up to 15/2 and adding seven spans.
    assert edges[0, 0] >= curve.T[0] + 5 - 1e-10
    assert edges[-1, 1] <= curve.T[-1] - 5 + 1e-10
    assert np.all(edges[1:, 0] >= edges[:-1, 1] - 1e-10)

    per_width = (edges[:, 1] - edges[:, 0]) / [ev.p["width_K"] for ev in events]
    pending = np.array([3. if ev.is_step else 2. for ev in events])
    rng = np.random.default_rng([seed, 12, 0])
    quantiles = rng.uniform(size=len(events))
    for rank, i in enumerate(rng.permutation(len(events))):
        ev = events[i]
        low, high = pending[i], 10 if ev.is_step else 15
        # At full separation the minimum occupied length is a sum, in either scan direction.
        others = math.fsum(span * w for j, (span, w) in enumerate(zip(per_width, pending)) if j != i)
        upper = min(high, (90 - others) / per_width[i])
        budget = ev.info["width-budget"]
        assert budget["rank"] == rank
        assert budget["allowed_K"] == pytest.approx([low, upper], abs=2e-9, rel=0)
        pending[i] = low + quantiles[i] * (upper - low)
        assert ev.p["width_K"] == pytest.approx(pending[i], abs=2e-9, rel=0)


def test_five_fixed_steps_immediately_either_side_of_the_capacity(monkeypatch):
    cfg = (load().only(["event-number", "step-width", "event-gap"])
           .set("base", event="glass_transition").set("event-number", count=5).set("event-gap", share=1))
    # Crossings of (1 + tanh(2x/w))/2 at 2% and 98% differ by w * atanh(0.96).
    share = 1 / (100 * 5 * math.atanh(0.96))
    (curve,) = make_plot(cfg.set("step-width", width=(90 - 1e-6) * share), 4).curves
    assert len(curve.drawn_events) == 5
    edges = np.array([_crossings(ev) for ev in curve.drawn_events])
    gaps = np.r_[edges[0, 0] - curve.T[0] - 5, edges[1:, 0] - edges[:-1, 1], curve.T[-1] - 5 - edges[-1, 1]]
    assert min(gaps) >= -1e-10
    assert sum(gaps) == pytest.approx(1e-6, abs=1e-10, rel=0)

    def unexpected(*args):
        pytest.fail("the impossible count must be rejected before drawing the initial event shapes")

    monkeypatch.setattr("dscgen.stages.draw_events", unexpected)
    with pytest.raises(PlotFailed, match=r"event-number\.count.*minimum widths"):
        make_plot(cfg.set("step-width", width=(90 + 1e-6) * share), 4)
