"""Item 23, noise-level."""
import numpy as np
import pytest

from dscgen import ConfigError, load, make_plot

from .helpers import with_test_mutators
from .test_points import check_scene


def cfg_with(sigma):
    return load().only(["noise-level"]).set("noise-level", sigma=sigma)


def test_sd_is_sigma_times_the_height_of_the_highest_event():
    ratios = []
    for seed in range(16):
        s = make_plot(cfg_with([0.03, 0.03]), seed)
        (c,) = s.curves
        assert c.noise_sd == pytest.approx(0.03 * c.highest.height)
        ratios.append(c.noise_values.std() / c.noise_sd)  # 1001 normal numbers: sd within about 2.2 %
    assert np.mean(ratios) == pytest.approx(1, abs=0.015)
    assert max(abs(np.array(ratios) - 1)) < 0.12  # 1001 normal numbers: sd within about 2.2 %


def test_sigma_is_drawn_from_the_interval_for_each_curve():
    with with_test_mutators() as cfg:  # test-curves: 1 to 3 curves
        cfg = cfg.only(["noise-level", "test-curves"]).set("noise-level", sigma=[0.01, 0.08])
        seen = []
        for seed in range(12):
            s = make_plot(cfg, seed)
            sigmas = s.runs["noise-level"].values["sigma"]
            assert len(sigmas) == len(s.curves) and all(0.01 <= v <= 0.08 for v in sigmas)
            for c, v in zip(s.curves, sigmas):
                assert c.noise_sd == pytest.approx(v * c.highest.height)
            seen += sigmas
        assert len(set(seen)) == len(seen) and max(seen) - min(seen) > 0.03


def test_zero_noise_gives_the_noise_free_curve():
    for seed in range(4):
        (c,) = make_plot(cfg_with([0, 0]), seed).curves
        assert c.noise_sd == 0 and np.array_equal(c.noisy, c.clean)


def test_the_noise_is_the_bases_with_another_sd():
    # the same normal numbers, scaled: only the level changed
    for seed in range(4):
        base = make_plot(load(), seed).curves[0]
        (c,) = make_plot(cfg_with([0.05, 0.05]), seed).curves
        assert np.allclose(c.noise_values / c.noise_sd, base.noise_values / base.noise_sd)
        assert np.array_equal(c.clean, base.clean) and np.array_equal(c.T, base.T)


def test_right_answers_and_points_in_plot_units_do_not_change():
    for seed in range(6):
        a, b = make_plot(load(), seed).curves[0], make_plot(cfg_with([0, 0.1]), seed).curves[0]
        (ea,), (eb,) = a.drawn_events, b.drawn_events
        assert ea.truth == eb.truth and ea.plot_points == eb.plot_points  # on the noise-free curve


def test_points_are_on_the_drawn_line():
    cfg = cfg_with([0, 0.01])
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(12)) == 12


def test_limits():
    for bad in ([-0.1, 0.5], [0.2, 1], [0.5, 1.5], [0.3, 0.1]):
        with pytest.raises(ConfigError):
            cfg_with(bad)
    cfg_with([0, 0.999])
