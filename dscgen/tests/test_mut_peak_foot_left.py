"""Item 12, peak-foot-left."""
import numpy as np
import pytest

from dscgen import MUTATORS, ConfigError, PlotFailed, load, make_plot
from dscgen.mutator import Mutator
from dscgen.mutators.peak_foot_left import TABLE_ERROR, exact_reach, tabulated_reach, table
from dscgen.mutators.peak_width import widest
from dscgen.scene import Event

from .test_points import check_scene

STEP = 0.001
X = np.arange(-80_000, 80_001) * STEP  # K from the event's center, 0 included
PEAKS = ["melting", "crystallization"]


def cfg_with(share, stretch, *others):
    return load().only(["peak-foot-left", *others]).set("peak-foot-left", share=share, stretch=stretch)


def generator_event(ev):
    """The event with the generator's own shape."""
    return Event(dict(ev.p))


def crossings(size, level):
    """Distances before and after 0 at which `size` (on X) falls to `level`, by linear interpolation."""
    above = np.flatnonzero(size > level)
    i, j = above[0], above[-1]
    left = X[i - 1] + (level - size[i - 1]) / (size[i] - size[i - 1]) * STEP
    right = X[j] + (size[j] - level) / (size[j] - size[j + 1]) * STEP
    return -left, right


def test_each_slope_is_the_old_one_mixed_with_its_stretch_and_keeps_its_half_width():
    cfg = cfg_with([0, 0.45], [1.5, 6], "event-number").set("event-number", count=[1, 3]).set("base", event=PEAKS)
    for seed in range(5):
        s = make_plot(cfg, seed)
        for ev in s.curves[0].drawn_events:
            old = generator_event(ev)
            P = np.abs(old.profile(ev.center + X)) / ev.height
            new = np.abs(ev.profile(ev.center + X)) / ev.height
            assert np.allclose(crossings(new, 0.5), crossings(P, 0.5), atol=1e-6)  # width at half height stays
            info = ev.info["peak-foot-left"]
            for side, x1, u, k in zip((-1, 1), crossings(P, 0.5), info["share"], info["stretch"]):
                # M(x) = (1 − u) P(c ± x) + u P(c ± x/k) on a fine grid, independently of the mutator's root finding
                x = np.arange(0, 80, STEP)
                M = (1 - u) * old.unit_shape(ev.center + side * x) + u * old.unit_shape(ev.center + side * x / k)
                x, M = x[M > 1e-9], M[M > 1e-9]  # strictly decreasing
                x2 = np.interp(-0.5, -M, x)
                at = np.array([0.3, 1, 2, 4]) * x1
                want = np.interp(at * x2 / x1, x, M)  # P(c ± x) → M(x · x2 / x1)
                got = ev.unit_shape(ev.center + side * at)
                assert np.allclose(got, want, atol=1e-6), (seed, side)


def test_the_foot_reaches_further_and_the_reach_is_the_profiles():
    cfg = cfg_with([0.15, 0.3], [2, 3], "event-number").set("event-number", count=[2, 3]).set("base", event=PEAKS)
    for seed in range(5):
        s = make_plot(cfg, seed)
        w, r = s.window, s.rules
        spans = []
        for ev in s.curves[0].events:
            new = np.abs(ev.profile(ev.center + X)) / ev.height
            old = np.abs(generator_event(ev).profile(ev.center + X)) / ev.height
            reach = crossings(new, r.reach_level)
            assert all(a > 1.1 * b for a, b in zip(reach, crossings(old, r.reach_level)))  # a long foot
            assert np.allclose(ev.reach(w.width, r.reach_level), reach, rtol=TABLE_ERROR, atol=1e-3)  # tabulated
            spans.append((ev.center - reach[0], ev.center + reach[1]))
        tol = TABLE_ERROR * max(b - a for a, b in spans) + 1e-3
        assert spans[0][0] >= w.mid - w.width / 2 + r.margin_K - tol
        assert spans[-1][1] <= w.mid + w.width / 2 - r.margin_K + tol
        assert all(a[1] <= b[0] + 2 * tol for a, b in zip(spans, spans[1:]))


def test_a_lone_peak_lies_whole_inside_the_window():
    cfg = cfg_with([0.3, 0.45], [5, 8]).set("base", event=PEAKS)
    for seed in range(6):
        s = make_plot(cfg, seed)
        w, r = s.window, s.rules
        (ev,) = s.curves[0].events
        left, right = crossings(np.abs(ev.profile(ev.center + X)) / ev.height, r.reach_level)
        tol = TABLE_ERROR * (left + right) + 1e-3
        assert ev.center - left >= w.mid - w.width / 2 + r.margin_K - tol
        assert ev.center + right <= w.mid + w.width / 2 - r.margin_K + tol
        assert abs(ev.truth["peak_C"] - ev.center) <= 0.01 and ev.truth["onset_C"] < ev.truth["peak_C"]


def test_no_share_keeps_the_shape():
    cfg = cfg_with(0, [2, 4]).set("base", event=PEAKS)
    for seed in range(3):
        (ev,) = make_plot(cfg, seed).curves[0].events
        T = ev.center + X[::50]
        assert np.allclose(ev.profile(T), generator_event(ev).profile(T), rtol=0, atol=1e-12 * ev.height)


def test_with_peak_skew_the_share_and_width_stay():
    cfg = cfg_with([0.1, 0.4], [2, 5], "peak-skew").set("peak-skew", share=[0.1, 0.9]).set("base", event=PEAKS)
    for seed in range(4):
        (ev,) = make_plot(cfg, seed).curves[0].events
        (alpha,) = ev.info["peak-skew"]["share"]
        before, after = crossings(np.abs(ev.profile(ev.center + X)) / ev.height, 0.5)
        width = sum(crossings(np.abs(generator_event(ev).profile(ev.center + X)) / ev.height, 0.5))
        assert before / (before + after) == pytest.approx(alpha, rel=1e-5)  # 11 builds on 12's exact x1
        assert before + after == pytest.approx(width, rel=1e-6)


def test_a_reshaped_peak_is_solved_on_its_own_shape():
    """A peak reshaped before this mutator (here by a stretch of 1, the same profile) is solved on the shape it has,
    by its own evaluations, to the same slopes as the generator's peak; its reach is exact roots, not the table."""
    def stretch_by_one(scene, m):
        def drawn(scene, curve, ev, j):
            old = ev.shape
            ev.wrap_shape(lambda T, e: old(e.center + (T - e.center) / 1.0, e), lambda lr: lr)
        scene.on("event_drawn", drawn)

    cfg = cfg_with([0.1, 0.4], [2, 5]).set("base", event=PEAKS)
    MUTATORS["test-prewrap"] = Mutator(9100, "test-prewrap", "events", {}, stretch_by_one, order=10.4)
    try:
        wrapped = cfg.update({"mutators": {"test-prewrap": {"on": True, "p": 1}}})
        for seed in range(2):
            (a,), (b,) = make_plot(cfg, seed).curves[0].events, make_plot(wrapped, seed).curves[0].events
            assert np.allclose(b.profile(b.center + X[::100]), a.profile(a.center + X[::100]), rtol=0,
                               atol=1e-9 * a.height)
            exact = crossings(np.abs(b.profile(b.center + X)) / b.height, 0.02)
            assert np.allclose(b.reach(100, 0.02), exact, rtol=0, atol=1e-3)
            assert np.allclose(a.reach(100, 0.02), exact, rtol=TABLE_ERROR, atol=1e-3)
    finally:
        MUTATORS.pop("test-prewrap")


def test_steps_alone_keep_the_base_plot():
    steps = load().set("base", event="glass_transition")
    for seed in range(3):
        assert make_plot(steps.only(["peak-foot-left"]), seed).output == make_plot(steps, seed).output


def test_points_are_on_the_drawn_lines():
    cfg = cfg_with([0.12, 0.22], [3, 3.5], "event-number", "curve-count").set("base", noise="low")
    cfg = cfg.set("event-number", count=[1, 3]).set("curve-count", count=[1, 3])
    made = 0
    for seed in range(8):
        try:
            assert check_scene(make_plot(cfg, seed)) > 0
            made += 1
        except PlotFailed:
            pass
    assert made >= 6


def test_the_table_is_within_its_bound():
    rng = np.random.default_rng(5)
    table(0.02)
    for i in range(120):
        skew = 0.0 if i % 6 == 0 else float(rng.uniform(0.3, 1.0))
        u, k = rng.uniform(0.05, 0.5, 2), np.exp(rng.uniform(0, np.log(8), 2))
        exact = [exact_reach(skew, side, [uu], [kk], 0.02)[0] for side, uu, kk in zip((-1, 1), u, k)]
        assert tabulated_reach(skew, u, k, 0.02) == pytest.approx(exact, rel=TABLE_ERROR)
    for skew, u, k in ((0.2, (0.1, 0.1), (2, 2)), (0.5, (0.03, 0.1), (2, 2)), (0.5, (0.1, 0.1), (2, 9))):
        assert tabulated_reach(skew, u, k, 0.02) is None  # outside the table: roots


def test_six_or_more_events_per_curve_are_warned():
    cfg = load().only(["peak-foot-left", "event-number"])
    assert "6 or more peaks with feet often do not fit" in cfg.set("event-number", count=[0, 6]).check()
    assert "often do not fit" not in cfg.set("event-number", count=[0, 5]).check()
    assert "often do not fit" not in load().only(["peak-foot-left"]).set("event-number", count=[0, 8]).check()


def test_peak_width_counts_the_feet():
    cfg = load().only(["peak-width", "peak-foot-left"])
    assert "WARNING" not in cfg.set("peak-width", width=[0.008, 0.16]).check()  # the protocol's numbers fit
    text = cfg.set("peak-width", width=[0.008, 0.2]).check()
    assert "width B = 0.2: a Gaussian peak with peak-foot-left's longest feet (0.22, 3.5) wider than 0.163" in text
    # the limit: a Gaussian peak that wide with those feet just fills the 90 K between the margins
    width_K = widest(cfg)[0] * 100
    assert sum(exact_reach(0.0, side, [0.22], [3.5], 0.02)[0] for side in (-1, 1)) * width_K == pytest.approx(90)


def test_limits():
    for share, stretch in ((0.5, 3), ([0.1, 0.5], 3), (-0.1, 3), ([0.3, 0.2], 3), (0.1, 1), (0.1, [0.5, 3]),
                           (0.1, [4, 3])):
        with pytest.raises(ConfigError):
            cfg_with(share, stretch)
