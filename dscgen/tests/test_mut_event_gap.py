"""Item 2, event-gap."""
import io
from itertools import permutations

import numpy as np
import pytest
from PIL import Image
from scipy.stats import kstest

from dscgen import MUTATORS, ConfigError, PlotFailed, load, make_plot
from dscgen.mutator import Mutator
from dscgen.labels import record
from dscgen.mutators.event_gap import draw_centers, feasible_order, place_apart
from dscgen.mutators.return_loop import back_events
from dscgen.scene import Curve, Event, Scene
from dscgen.stages import events_prepare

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
        lo, hi = w.start + r.margin_K, w.start + w.width - r.margin_K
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
    lo, hi = w.start + r.margin_K, w.start + w.width - r.margin_K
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


def test_conditional_intervals_are_uniform_in_both_directions():
    # Three equal spans 2 K and share 1. In draw order the allowed right ends are 5, 7 and 9 K.
    rng = np.random.default_rng(42)
    starts = [0, 0, 0]
    directions, quantiles = [], []
    for _ in range(500):
        centers, reverse = draw_centers([(1, 1)] * 3, 1, 0, 10, rng)
        directions.append(reverse)
        x = [10 - v for v in centers] if reverse else centers
        starts[np.argmin(x)] += 1
        a, b, c = sorted(x)
        assert 1 <= a <= 5 and a + 2 <= b <= 7 and b + 2 <= c <= 9
        quantiles.append([(a - 1) / 4, (b - a - 2) / (5 - a), (c - b - 2) / (7 - b)])
    assert 200 < sum(directions) < 300
    assert min(starts) > 125 and max(starts) < 210
    for column in np.array(quantiles).T:
        assert kstest(column, "uniform").pvalue > 1e-3


def test_exact_fit_and_just_too_wide():
    rng = np.random.default_rng(4)
    spans = [(10., 10.), (10., 10.)]
    centers, _ = draw_centers(spans, 1, 105, 145, rng)
    assert sorted(centers) == [115, 135]
    assert draw_centers(spans, 1, 105, 145 - 1e-8, rng) is None


def test_crowded_curve_keeps_the_first_shapes_and_the_other_shares():
    cfg = (load().only(["event-gap", "event-number", "curve-count", "peak-foot-left"])
           .set("event-number", count=[0, 8]).set("curve-count", count=15))
    s = make_plot(cfg, 400004736)
    assert sum(len(c.drawn_events) for c in s.curves) == 57
    rec = record(s, "test.png")
    shares = np.random.default_rng([s.seed, 100, 5]).uniform(0.3, 0.55, len(s.curves))
    for c, row, share in zip(s.curves, rec["curves"], shares, strict=True):
        info = row["info"]["event-gap"]
        assert info["share"] == [share] and info["method"] == ["conditional"]
        assert all(gap >= share * touch for _, _, gap, touch in pairs(s, c))
    c = s.curves[0]
    assert c.info["event-gap"]["draw"] == [1]
    # Reproducible width draws, then an independent check at both 2% crossings on the isolated peak.
    widths = [5.458566412318933, 8.715811011609695, 6.20883244341148, 8.248582096783949,
              8.43995999248992, 3.1091122631799557, 3.498102430592821]
    assert [ev.p["width_K"] for ev in c.events] == pytest.approx(widths, abs=1e-11)
    ev = c.events[1]
    assert ev.kind == "melting"
    assert ev.info["peak-foot-left"]["share"] == pytest.approx([0.20277835837798924, 0.16525976747116403])
    assert ev.info["peak-foot-left"]["stretch"] == pytest.approx([3.2736083967899448, 3.165055267762761])
    edge = ev.center + np.array([-22.497681738718846, 21.447869869714825])
    assert np.abs(ev.profile(edge)) / ev.height == pytest.approx([0.02, 0.02], abs=1e-10)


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
    monkeypatch.setattr("dscgen.stages.MAX_TRIES", 1)
    assert len(make_plot(cfg_with([1, 1], count=(8, 8)), 1).curves[0].events) == 8
    impossible = (cfg_with([1, 1], count=(8, 8)).set("base", event="glass_transition")
                  .set("step-width", on=True, p=1, width=0.1))
    with pytest.raises(PlotFailed, match="found no places"):
        make_plot(impossible, 1)


def test_possible_centers_match_exhaustive_orders():
    def fits(order, room, share):
        # Pack from the right, checking each left boundary independently of the subset calculation.
        center, left = room, 0
        for a, b in order:
            center = min(room - b, center - share * (left + b))
            if center < a:
                return False
            left = a
        return True

    spans = [(4, 9), (12, 3), (2, 2), (7, 1)]
    for share in (0.25, 0.5, 1):
        for room in range(10, 43):
            possible = any(fits(order, room, share) for order in permutations(spans))
            result = feasible_order(spans, share, room, list(range(len(spans))))
            assert (result is not None) == possible
            if result is not None:
                order, centers = result
                assert sorted(order) == list(range(len(spans)))
                assert all(spans[i][0] <= x <= room - spans[i][1] for i, x in zip(order, centers))
                for j, (a, b) in enumerate(zip(order, order[1:])):
                    assert centers[j + 1] - centers[j] >= share * (spans[a][1] + spans[b][0])


@pytest.mark.parametrize("half", [30, 50])
def test_impossible_draws_report_a_lower_bound(half):
    s = make_plot(cfg_with([0.3, 0.3], count=(2, 2)), 3)
    c = s.curves[0]
    s.rules.max_tries = 1
    for ev in c.events:
        ev.reach = lambda span, level: (half, half)
    with pytest.raises(PlotFailed, match="all sampled widths exceed") as exc:
        place_apart(s, c, 1.0, np.random.default_rng(1))
    assert "90 K available" in str(exc.value)
    assert f"minimum space lower bound {4 * half} K" in str(exc.value)


class FixedDraws:
    def __init__(self, *values):
        self.values = iter(values)

    def uniform(self):
        return next(self.values)


@pytest.mark.parametrize("direction, shift, quantile", [
    ("heating", None, 0.005), ("cooling", None, 0.995), ("heating", 0.99, 0.5), ("cooling", 0.99, 0.5),
])
def test_refining_a_reach_keeps_the_draw_and_reserves_the_return(direction, shift, quantile):
    s = Scene(load(), 1)
    s.window.mid = 50.043  # recorded window [0, 100]
    ev = Event(dict(event="melting", event_C=50., height=1., width_K=10., skew=0.))
    c = Curve(0, "low", "flat", direction=direction, events=[ev])
    s.curves = [c]
    events_prepare(s)
    s.rules.mirror_shift = shift
    ev.reach = lambda span, level: (10., 10.)  # intentionally shorter than the true Gaussian reach
    place_apart(s, c, 0.5, FixedDraws(quantile))  # exactly one draw available
    exact = 5 * np.sqrt(np.log(50) / np.log(2))
    assert ev.center == pytest.approx(5 + exact + quantile * (90 - 2 * exact), abs=1e-10)
    assert ev.reach(100, 0.02) == pytest.approx((exact, exact), abs=1e-10)
    if shift is not None:
        back = "heating" if direction == "cooling" else "cooling"
        ((ev, _),) = back_events(s, c, back, shift)
    assert max(np.abs(ev.profile(np.array([5, 95])))) <= 0.02


def test_a_warning_for_large_shares_with_many_events():
    def warnings(share, count, on=True):
        text = cfg_with(share, count=count).set("event-number", on=on).check()
        return [line for line in text.splitlines() if "WARNING: share up to" in line]

    def figures(share, count):
        return [("seven or more events" in w, "cannot overlap" in w) for w in warnings(share, count)]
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
