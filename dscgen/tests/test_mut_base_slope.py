"""Item 15, base-slope."""
import numpy as np
import pytest

from dscgen import ConfigError, load, make_plot

from .test_points import check_scene

KEY = "base-slope"


def cfg_with(slope, **base):
    cfg = load().only([KEY]).set(KEY, slope=slope)
    return cfg.set("base", **base) if base else cfg


def reference(**base):
    """The same plots with the mutator off."""
    return load().set("base", **base) if base else load()


def measured_slope(seed, cfg, ref):
    """The drawn linear term of the first curve, read from the noise-free curves: the base slope plus the fitted change
    of the clean curve against the base plot's, which is (new - old)·u."""
    s, b = make_plot(cfg, seed), make_plot(ref, seed)
    c, c0 = s.curves[0], b.curves[0]
    u = (c.T - s.window.mid) / (s.window.width / 2)
    delta, offset = np.polyfit(u, c.clean - c0.clean, 1)
    assert abs(offset) < 1e-9 * c.highest.height  # nothing but the linear term changed
    return s, c, c0.baseline_parts[0].slope + delta


def test_slope_is_the_drawn_share_of_the_highest_height():
    base = dict(baseline=["sloped", "curved"], noise=["low"])
    cfg, ref = cfg_with([0.3, 0.9], **base), reference(**base)
    signs = set()
    for seed in range(20):
        s, c, slope = measured_slope(seed, cfg, ref)
        info = c.info[KEY]
        (share,), (sign,) = info["slope"], info["sign"]
        assert 0.3 <= share <= 0.9
        assert slope == pytest.approx(sign * share * c.highest.height, rel=1e-6)
        assert 0.3 <= abs(slope) / c.highest.height <= 0.9 + 1e-6
        signs.add(sign)
    assert signs == {-1, 1}


def test_flat_baseline_stays_flat_and_nothing_else_changes():
    cfg = cfg_with([0.5, 0.9], baseline=["flat"])
    for seed in range(6):
        s, b = make_plot(cfg, seed), make_plot(load().set("base", baseline=["flat"]), seed)
        assert np.array_equal(s.curves[0].clean, b.curves[0].clean) and KEY not in s.curves[0].info
    s, b = make_plot(cfg_with([0.5, 0.9], baseline=["sloped"]), 3), make_plot(load().set("base", baseline=["sloped"]), 3)
    assert [e.truth for e in s.curves[0].drawn_events] == [e.truth for e in b.curves[0].drawn_events]  # same answers
    assert s.curves[0].events[0].p == b.curves[0].events[0].p


def test_off_by_p_is_the_base_plot():
    for seed in range(4):
        assert make_plot(load().only([KEY]).set(KEY, p=0), seed).output == make_plot(load(), seed).output


def test_points_stay_on_the_ink():
    cfg = cfg_with([0.1, 2.0], noise=["low"])
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(12)) == 12


def test_limits():
    with pytest.raises(ConfigError, match="below the limit"):
        cfg_with([-0.1, 0.5])
    with pytest.raises(ConfigError, match="A = 2 > B = 1"):
        cfg_with([2, 1])
