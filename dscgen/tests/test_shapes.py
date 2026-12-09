"""The core's copy of the generator's peak, its half-widths, and replacing an event's reach with its shape."""
import numpy as np
import pytest

from dscgen import make_plot, shapes
from dscgen._bench import generator
from dscgen.scene import Event
from dscgen.shapes import generator_reach, skewed_reach_per_width

from .helpers import with_test_mutators


def test_peak_shape_equals_the_generators_bit_for_bit():
    rng = np.random.default_rng(7)
    skews = np.concatenate([[0.0, 0.3, 1.0, 0.05, 3.0], rng.uniform(0.3, 1.0, 150), rng.uniform(0.01, 8.0, 50)])
    for k in skews:
        T = np.linspace(-40, 80, int(rng.integers(300, 6000)))
        center, fwhm = float(rng.uniform(-5, 5)), float(rng.uniform(2, 15))
        assert np.array_equal(shapes.peak_shape(T, center, fwhm, float(k)),
                              generator.peak_shape(T, center, fwhm, float(k))), k


def test_half_widths():
    assert shapes.half_widths(0) == (0.5, 0.5)
    for k in (0.3, 0.6, 1.0):
        left, right = shapes.half_widths(k)
        assert left + right == pytest.approx(1) and left < 0.5 < right  # the tail is on the right
        fwhm = 8.0
        T = np.array([-left * fwhm, 0.0, right * fwhm])  # the half-height points and the top, top at 0
        y = shapes.peak_shape(T, 0.0, fwhm, k)
        assert y[1] == pytest.approx(1) and y[0] == pytest.approx(0.5, abs=1e-3) and y[2] == pytest.approx(0.5, abs=1e-3)


def test_closed_form_reach_matches_the_profile():
    rng = np.random.default_rng(2)
    for kind in ("melting", "glass_transition"):
        for _ in range(20):
            ev = Event(generator.draw_params("low", "flat", kind, rng))
            fast = ev.reach(100, 0.02)
            ev.wrappers = [lambda T, y, e: y]  # same profile, measured on the grid
            assert np.allclose(fast, ev.reach(100, 0.02), atol=0.06)
    assert skewed_reach_per_width(0.5, 0.02)[1] > skewed_reach_per_width(0.5, 0.02)[0]


def test_a_mutator_can_replace_reach_with_shape():
    with with_test_mutators() as cfg:
        cfg = cfg.only(["test-events", "test-shape"]).set("test-events", k=[3, 3])
        s = make_plot(cfg, 4)
        for ev in s.curves[0].events:  # the wrapped shape (squared) is measured on the grid
            assert ev.reach(100, 0.02)[0] < Event(dict(ev.p)).reach(100, 0.02)[0]
        ev = s.curves[0].events[0]
        ev.reach = lambda span, level: (1.0, 2.0)
        assert ev.reach(100, 0.02) == (1.0, 2.0)


LEVEL = 0.02


def fine_reach(ev, level=LEVEL):
    """The reach measured on the event's current profile at 0.001 K."""
    x = np.arange(-80, 80, 0.001)
    size = np.abs(ev.profile(ev.center + x)) / ev.height
    moving = (size > level) & (size < 1 - level) if ev.is_step else size > level
    return float(-x[moving][0]), float(x[moving][-1])


def mirror(ev):
    old = ev.shape
    ev.wrap_shape(lambda T, e: old(2 * e.center - T, e), reach_map=lambda lr: (lr[1], lr[0]))


def stretch(ev, k):
    old = ev.shape
    ev.wrap_shape(lambda T, e: old(e.center + (T - e.center) / k, e), reach_map=lambda lr: (lr[0] * k, lr[1] * k))


def skewed(skew=0.9, width=10.0):
    return Event({"event": "crystallization", "event_C": 150.0, "width_K": width, "skew": skew, "height": 1.0})


def test_a_mirror_keeps_the_generator_reach_mirrored():
    ev = skewed()
    before = ev.reach
    left, right = before(100, LEVEL)
    assert np.allclose((left, right), fine_reach(ev), atol=0.01) and left < right  # the tail is on the right
    mirror(ev)
    assert ev.reach(100, LEVEL) == pytest.approx((right, left))
    assert np.allclose(ev.reach(100, LEVEL), fine_reach(ev), atol=0.01)
    assert before(100, LEVEL) == (left, right)  # a reach saved before still belongs to the old shape


def test_wrappers_compose():
    for skew, width in ((0.9, 10.0), (0.4, 3.0), (0.0, 7.0)):
        ev = skewed(skew, width)
        left, right = generator_reach(ev, LEVEL)
        stretch(ev, 1.5)
        mirror(ev)
        assert ev.reach(100, LEVEL) == pytest.approx((1.5 * right, 1.5 * left))
        assert np.allclose(ev.reach(100, LEVEL), fine_reach(ev), atol=0.01), (skew, width)


def test_a_wrap_without_a_map_measures_the_new_profile():
    ev = skewed()
    old = ev.shape
    ev.wrap_shape(lambda T, e: old(T, e) ** 2)
    assert np.allclose(ev.reach(100, LEVEL), fine_reach(ev), atol=0.06)  # measured on the 0.05 K grid


def test_placement_with_wrapped_shapes_keeps_the_rules():
    with with_test_mutators() as cfg:
        cfg = cfg.only(["test-events", "test-mirror"]).set("test-events", k=[4, 6])
        for seed in range(8):
            s = make_plot(cfg, seed)
            w, r = s.window, s.rules
            for c in s.curves:
                spans = [(ev.center - a, ev.center + b) for ev in c.events for a, b in [fine_reach(ev)]]
                assert spans[0][0] >= w.mid - w.width / 2 + r.margin_K - 0.01
                assert spans[-1][1] <= w.mid + w.width / 2 - r.margin_K + 0.01
                assert all(left[1] <= right[0] + 0.01 for left, right in zip(spans, spans[1:])), seed


def test_a_wrapper_appended_after_a_set_reach_is_measured():
    ev = skewed()
    mirror(ev)
    mapped = ev.reach(100, LEVEL)
    ev.wrappers.append(lambda T, y, e: y * np.abs(y) / e.height)  # a narrower profile
    measured = ev.reach(100, LEVEL)
    assert measured != pytest.approx(mapped, abs=0.5)
    assert np.allclose(measured, fine_reach(ev), atol=0.06)  # on the 0.05 K grid
    ev.wrappers.pop()
    assert ev.reach(100, LEVEL) == mapped


def test_exponnorm_pdf_and_unit_peak():
    from scipy.stats import exponnorm
    rng = np.random.default_rng(11)
    for K in np.concatenate([rng.uniform(0.3, 1.0, 40), rng.uniform(0.01, 10, 40), [0.999999, 1.0, 1.000001]]):
        x = np.concatenate([np.arange(-20, 40, 0.37), [1 / K, 0.0]])
        assert np.array_equal(shapes.exponnorm_pdf(x, float(K)), exponnorm.pdf(x, K=float(K))), K
    for k in (0.3, 0.55, 1.0, 3.0):
        u = shapes.unit_peak(k)
        assert (u.before, u.after) == shapes.half_widths(k) and u.before + u.after == pytest.approx(1)
        y = shapes.peak_shape(np.array([0.0, -u.before * 8, u.after * 8]), 0.0, 8.0, k)
        assert y[0] == pytest.approx(1) and y[1:] == pytest.approx([0.5, 0.5], abs=2e-3)
