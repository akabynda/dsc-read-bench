"""Item 7, height-ratio."""
import io

import numpy as np
import pytest
from PIL import Image

from dscgen import ConfigError, load, make_plot
from dscgen.stages import SCALED

from .helpers import ink


def cfg_with(ratio, count=(2, 6), curves=(1, 3)):
    return (load().only(["event-number", "curve-count", "height-ratio"]).set("event-number", count=list(count))
            .set("curve-count", count=list(curves)).set("height-ratio", ratio=ratio))


def events(s):
    return [ev for c in s.curves for ev in c.events]


def test_the_lowest_event_is_the_drawn_share_of_the_highest():
    lifted = 0
    for seed in range(12):
        s = make_plot(cfg_with([0.0075, 0.2]), seed)
        raw = make_plot(cfg_with([1e-9, 1e-9]), seed)  # the same events, none lifted (no event is that low)
        (r,) = s.runs["height-ratio"].values["ratio"]
        assert 0.0075 <= r <= 0.2
        highest = max(ev.height for c in s.curves for ev in c.drawn_events)
        assert highest == max(ev.height for c in raw.curves for ev in c.drawn_events)
        for ev, before in zip(events(s), events(raw)):
            assert ev.height == pytest.approx(max(before.height, r * highest), rel=1e-12)
            for q in SCALED:  # baseline and noise settings lifted with it
                assert ev.p[q] == pytest.approx(before.p[q] * ev.height / before.height, rel=1e-12, abs=1e-15)
            lifted += ev.height > before.height
        lowest = min(ev.height for ev in events(s))
        assert lowest >= r * highest * (1 - 1e-12)
        if any(ev.height > before.height for ev, before in zip(events(s), events(raw))):
            assert lowest == pytest.approx(r * highest, rel=1e-12)
    assert lifted > 5


def test_a_fifth_is_the_core():
    base = (load().only(["event-number", "curve-count"]).set("event-number", count=[2, 4])
            .set("curve-count", count=[1, 2]))
    for seed in range(4):
        assert make_plot(cfg_with([0.2, 0.2], (2, 4), (1, 2)), seed).output == make_plot(base, seed).output


def test_a_small_ratio_leaves_a_step_at_its_own_height_next_to_a_peak():
    cfg = cfg_with([0.0075, 0.0075], curves=(1, 1)).set("base", noise="low")
    core = load().only(["event-number"]).set("event-number", count=[2, 6]).set("base", noise="low")
    steps = lifted_by_core = 0
    for seed in range(20):
        s, c = make_plot(cfg, seed), make_plot(core, seed)
        kinds = {ev.kind for ev in s.curves[0].events}
        if "glass_transition" not in kinds or kinds == {"glass_transition"}:
            continue
        for ev, base in zip(s.curves[0].events, c.curves[0].events):
            if ev.is_step:
                steps += 1
                assert 0.015 <= ev.height <= 0.1  # as drawn
                lifted_by_core += base.height > ev.height
        a = ink(Image.open(io.BytesIO(s.output)))  # the small step's Tg point is on the drawn line
        for (kind, *_), (x, y) in zip(s.points["names"], s.image.xy):
            if kind == "tg":
                col, row = int(np.floor(x)), int(np.floor(y))
                assert a[max(row - 2, 0):row + 3, max(col - 2, 0):col + 3].max() > 0.5, (seed, x, y)
    assert steps > 5 and lifted_by_core > 3


def test_a_lone_event_is_the_base_plot():
    for seed in range(4):
        assert make_plot(load().only(["height-ratio"]), seed).output == make_plot(load(), seed).output


def test_limits():
    for bad in (0, [0, 0.1], [0.1, 0.21], [0.15, 0.1], -0.01):
        with pytest.raises(ConfigError):
            cfg_with(bad)
    assert make_plot(cfg_with([1e-9, 0.2], (2, 2), (1, 1)), 0).rules.lift_ratio <= 0.2
