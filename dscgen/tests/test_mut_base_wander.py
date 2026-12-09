"""Item 17, base-wander."""
import numpy as np
import pytest

from dscgen import ConfigError, load, make_plot

from .test_points import check_scene

KEY = "base-wander"


def cfg_with(span, length, **base):
    cfg = load().only([KEY]).set(KEY, span=span, length=length)
    return cfg.set("base", **base) if base else cfg


def added(cfg, seed, ref=None):
    """The noise-free curves of the plot minus those of the base plot: what the mutator added."""
    s, b = make_plot(cfg, seed), make_plot(ref or load(), seed)
    return s, [c.clean - c0.clean for c, c0 in zip(s.curves, b.curves)]


def test_range_is_the_drawn_share_of_the_highest_height_with_zero_mean():
    cfg = cfg_with([0.1, 0.6], [0.05, 0.4])
    for seed in range(15):
        s, (d,) = added(cfg, seed)
        c = s.curves[0]
        (span,), (length,) = c.info[KEY]["span"], c.info[KEY]["length"]
        assert 0.1 <= span <= 0.6 and 0.05 <= length <= 0.4
        assert np.ptp(d) == pytest.approx(span * c.highest.height, rel=1e-6)
        assert abs(d.mean()) < 1e-6 * c.highest.height


def test_smoothing_length_sets_the_correlation():
    """Gaussian smoothing of sd σ = L·W: the correlation at lag 2σ is exp(-1) = 0.37 (the window's mean taken off
    lowers it a little), and at 10σ it has gone."""
    cfg = cfg_with([0.3, 0.3], [0.02, 0.02])
    near, far = [], []
    for seed in range(40):
        _, (d,) = added(cfg, seed)
        k = int(round(2 * 0.02 * 100 / 0.1))
        near.append(np.corrcoef(d[:-k], d[k:])[0, 1])
        far.append(np.corrcoef(d[:-5 * k], d[5 * k:])[0, 1])
    assert 0.25 < np.mean(near) < 0.5 and abs(np.mean(far)) < 0.1


def test_longer_length_is_smoother():
    rough = []
    for length in (0.03, 0.3):
        cfg = cfg_with([0.3, 0.3], [length, length])
        lines = [added(cfg, seed)[1][0] for seed in range(10)]
        rough.append(np.mean([np.abs(np.diff(d, 2)).mean() / np.ptp(d) for d in lines]))  # per unit of range
    assert rough[0] > 4 * rough[1]


def test_each_curve_has_its_own_line():
    cfg = load().only([KEY, "curve-count"]).set("curve-count", count=[3, 3])
    cfg = cfg.set(KEY, span=[0.1, 0.6], length=[0.05, 0.4])
    ref = load().only(["curve-count"]).set("curve-count", count=[3, 3])
    s, lines = added(cfg, 5, ref)
    spans = [c.info[KEY]["span"][0] for c in s.curves]
    assert len(set(spans)) == 3
    for c, d, span in zip(s.curves, lines, spans):
        assert np.ptp(d) == pytest.approx(span * c.highest.height, rel=1e-6)
    assert not np.allclose(lines[0] / np.ptp(lines[0]), lines[1] / np.ptp(lines[1]))


def test_answers_do_not_change_and_off_is_the_base():
    cfg = cfg_with([0.1, 0.6], [0.05, 0.4])
    for seed in range(4):
        s, b = make_plot(cfg, seed), make_plot(load(), seed)
        assert [e.truth for e in s.curves[0].drawn_events] == [e.truth for e in b.curves[0].drawn_events]
        assert make_plot(load().only([KEY]).set(KEY, p=0), seed).output == b.output


def test_points_stay_on_the_ink():
    cfg = cfg_with([0.05, 0.5], [0.05, 0.4], noise=["low"])
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(12)) == 12


def test_limits():
    for span in ([0, 0.5], [0.1, 1], [-0.1, 0.5]):
        with pytest.raises(ConfigError):
            cfg_with(span, [0.1, 0.2])
    for length in ([0, 0.5], [0.1, 1.5]):
        with pytest.raises(ConfigError):
            cfg_with([0.1, 0.2], length)
    cfg_with([0.1, 0.2], [0.1, 1])  # L = 1 is allowed
    with pytest.raises(ConfigError, match="A = 0.5 > B = 0.1"):
        cfg_with([0.5, 0.1], [0.1, 0.2])


def test_the_smallest_length_still_works():
    cfg = cfg_with([0.2, 0.2], [1e-9, 1e-9])
    s, (d,) = added(cfg, 3)
    c = s.curves[0]
    # white noise on the 0.01 K grid: the range is that of the grid, not of the recorded points
    line = c.baseline_parts[-1](c.fine)
    assert np.ptp(line) == pytest.approx(0.2 * c.highest.height, rel=1e-6) and np.all(np.isfinite(d))
