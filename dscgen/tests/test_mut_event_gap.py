"""Item 5, event-gap."""
import io

import numpy as np
import pytest
from PIL import Image
from scipy.stats import kstest

from dscgen import MUTATORS, ConfigError, PlotFailed, load, make_plot
from dscgen.mutator import Mutator
from dscgen.mutators.event_gap import place_apart
from dscgen.scene import Curve

from .helpers import ink

GAUSS_AREA = np.sqrt(np.pi / (4 * np.log(2)))  # area of a Gaussian of height 1 and width 1 at half height


def cfg_with(share, count=(2, 6), curves=(1, 1)):
    return (load().only(["event-number", "curve-count", "event-gap"]).set("event-number", count=list(count))
            .set("curve-count", count=list(curves)).set("event-gap", share=share))


def pairs(s, c):
    """(left event, right event, distance of their centers, distance at which they touch) of each two neighbours."""
    w, r = s.window, s.rules
    reach = [ev.reach(w.width, r.reach_level) for ev in c.events]
    return [(a, b, b.center - a.center, ra[1] + rb[0])
            for a, b, ra, rb in zip(c.events, c.events[1:], reach, reach[1:])]


def tops_on_ink(s):
    """Peak tops and Tg points within 2 px of ink; their number."""
    a = ink(Image.open(io.BytesIO(s.output)))
    n = 0
    for (kind, *_), (x, y) in zip(s.points["names"], s.image.xy):
        if kind in ("peak", "tg"):
            col, row = int(np.floor(x)), int(np.floor(y))
            assert a[max(row - 2, 0):row + 3, max(col - 2, 0):col + 3].max() > 0.5, (s.seed, kind, x, y)
            n += 1
    return n


def test_neighbours_stand_at_least_the_drawn_share_of_their_touching_distance_apart():
    overlap = close = 0
    for seed in range(20):
        s = make_plot(cfg_with([0.3, 0.4], curves=(1, 3)), seed)
        w, r = s.window, s.rules
        lo, hi = w.mid - w.width / 2 + r.margin_K, w.mid + w.width / 2 - r.margin_K
        for c in s.curves:
            (share,) = c.info["event-gap"]["share"]  # one share per curve
            assert 0.3 <= share <= 0.4
            assert [ev.center for ev in c.events] == sorted(ev.center for ev in c.events)
            assert [ev.index for ev in c.events] == list(range(len(c.events)))
            for ev in c.events:  # each whole between the margins
                left, right = ev.reach(w.width, r.reach_level)
                assert ev.center - left >= lo - 1e-9 and ev.center + right <= hi + 1e-9
            for _, _, gap, touch in pairs(s, c):
                assert gap >= share * touch - 1e-9
                overlap += gap < touch
                close += gap < 0.5 * touch
    assert overlap > 10 and close > 2  # neighbours overlap, some by more than half their touching distance


def test_a_share_of_one_keeps_events_apart():
    for seed in range(6):
        s = make_plot(cfg_with([1, 1], count=(2, 3)), seed)
        assert all(gap >= touch - 1e-9 for c in s.curves for _, _, gap, touch in pairs(s, c))


def test_places_are_uniform_and_independent():
    """Called on its own: a lone event's place is uniform over the places where it fits, and of two events with a
    tiny share either may end up on the left."""
    rng = np.random.default_rng(0)
    s = make_plot(cfg_with([0.3, 0.3], count=(2, 2)), 3)
    w, r, c = s.window, s.rules, s.curves[0]
    lo, hi = w.mid - w.width / 2 + r.margin_K, w.mid + w.width / 2 - r.margin_K
    first, second = c.events
    places, first_left = [], 0
    for _ in range(400):
        c.events = [first]
        place_apart(s, c, 0.3, rng)
        left, right = first.reach(w.width, r.reach_level)
        places.append((first.center - lo - left) / (hi - right - lo - left))
        c.events = [first, second]
        place_apart(s, c, 1e-9, rng)  # every place fits: no redraw, the same two events
        first_left += c.events[0] is first
    assert kstest(places, "uniform").pvalue > 1e-3
    assert 120 < first_left < 280


def test_events_too_wide_for_any_places_are_drawn_again():
    """Two peaks 34 K wide at half height reach about 40 K to each side: at share 1 no places in the 90 K between the
    margins hold them both, so only drawing their params again can place them."""
    s = make_plot(cfg_with([1, 1], count=(2, 2)).set("base", event=["melting"]), 5)
    c = s.curves[0]
    for ev in c.events:
        ev.p.update(width_K=34.0, skew=0.0)
    place_apart(s, c, 1.0, np.random.default_rng(0))
    assert all(ev.p["width_K"] != 34.0 for ev in c.events)
    assert all(gap >= touch - 1e-9 for _, _, gap, touch in pairs(s, c))


def _add_curve(scene, m):
    scene.curves.append(Curve(len(scene.curves), "low", "flat", rate_K_per_min=scene.rate_K_per_min, mass_mg=5.0))


def test_a_curve_added_later_in_the_stage_draws_its_share():
    later = Mutator(9901, "test-add-curve", "events", {}, _add_curve)  # runs after event-gap
    cfg = cfg_with([0.3, 0.4])  # the protocol is read before the test mutator, which has no protocol file, is known
    MUTATORS[later.key] = later
    try:
        s = make_plot(cfg.update({"mutators": {later.key: {"on": True, "p": 1}}}), 2)
    finally:
        MUTATORS.pop(later.key)
    assert len(s.curves) == 2 and all(len(c.info["event-gap"]["share"]) == 1 for c in s.curves)


def test_each_event_keeps_its_own_right_answers():
    checked = 0
    for seed in range(12):
        s = make_plot(cfg_with([0.3, 0.3], count=(3, 5)).set("base", noise="low"), seed)
        for c in s.curves:
            for a, b, gap, touch in pairs(s, c):
                for ev in (a, b):
                    if ev.is_step:
                        continue
                    assert abs(ev.truth["peak_C"] - ev.center) < 0.05  # the top of the event alone
                    if gap < touch and ev.p["skew"] == 0:  # overlapped, yet ΔH is the area of this Gaussian alone
                        # (its tails past the window, at least 5 K beyond its 2 % points, hold under 2e-4 of it)
                        area = ev.height * ev.p["width_K"] * GAUSS_AREA
                        assert ev.truth["dH"] == pytest.approx(area / (c.rate_K_per_min / 60), rel=5e-4)
                        checked += 1
        assert tops_on_ink(s) == sum(len(c.drawn_events) for c in s.curves)
    assert checked > 3


def test_a_lone_event_is_the_base_plot():
    for seed in range(4):
        assert make_plot(load().only(["event-gap"]), seed).output == make_plot(load(), seed).output


def test_other_draws_stay():
    for seed in range(5):
        a = make_plot(load().only(["event-number"]).set("event-number", count=[3, 4]), seed)
        b = make_plot(cfg_with([0.3, 0.4], count=(3, 4)), seed)
        assert a.knobs == b.knobs and a.mass_mg == b.mass_mg and a.window.mid == b.window.mid
        assert a.runs["event-number"].values == b.runs["event-number"].values
        assert sorted(ev.kind for ev in a.curves[0].events) == sorted(ev.kind for ev in b.curves[0].events)


def test_events_without_places_make_the_plot_fail(monkeypatch):
    monkeypatch.setattr("dscgen.stages.MAX_TRIES", 20)  # 8 events a share 1 apart almost never fit; few tries suffice
    with pytest.raises(PlotFailed, match="found no places"):
        make_plot(cfg_with([1, 1], count=(8, 8)), 1)


def test_a_warning_for_large_shares_with_many_events():
    def warnings(share, count, on=True):
        text = cfg_with(share, count=count).set("event-number", on=on).check()
        return [line for line in text.splitlines() if "WARNING: share up to" in line]

    def figures(share, count):  # which measured case each warning quotes
        return [("with 8 events failed" in w, "with 6 events: share 1 failed" in w) for w in warnings(share, count)]
    assert figures([0.3, 0.55], (2, 7)) == figures([0.3, 0.41], (8, 8)) == [(True, False)]
    assert figures([0.3, 0.8], (2, 6)) == figures([0.5, 1], (6, 6)) == [(False, True)]
    assert figures([0.3, 1], (2, 8)) == [(True, False), (False, True)]  # both cases, each with its own figures
    assert not warnings([0.3, 0.4], (2, 8)) and not warnings([0.3, 0.55], (2, 6))
    assert not warnings([0.3, 0.79], (2, 6)) and not warnings([0.3, 1], (2, 5))
    assert not warnings([0.3, 1], (2, 8), on=False)


def test_limits():
    for bad in (0, [0, 0.5], [0.5, 1.01], [0.6, 0.4], -0.1):
        with pytest.raises(ConfigError):
            cfg_with(bad)
    for share in ([1e-6, 1e-6], [1, 1]):
        make_plot(cfg_with(share, count=(2, 2)), 0)
