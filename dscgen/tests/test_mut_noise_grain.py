"""Item 25, noise-grain."""
import numpy as np
import pytest

from dscgen import ConfigError, load, make_plot
from dscgen.mutators.noise_along import envelope
from dscgen.mutators.noise_grain import FWHM_PER_SD, grain, smooth_keeping_sd
from dscgen.scene import gaussian_noise

from .helpers import with_test_mutators
from .test_points import check_scene


def cfg_with(length):
    return load().only(["noise-grain"]).set("noise-grain", length=length)


def autocorr(z, lag):
    return float(np.mean(z[:-lag] * z[lag:]) / np.mean(z * z))


@pytest.mark.parametrize("sigma", [1.5, 5, 20])
def test_sd_is_kept_and_the_autocorrelation_is_the_gaussians(sigma):
    white = np.random.default_rng(1).normal(0, 0.7, 400_000)
    z = smooth_keeping_sd(white, sigma)
    assert z.std() == pytest.approx(0.7, rel=0.02)
    # smoothing independent numbers by a Gaussian of sd s gives the autocorrelation exp(-lag² / (4 s²))
    for lag in (int(sigma), int(2 * sigma)):
        assert autocorr(z, lag) == pytest.approx(np.exp(-lag**2 / (4 * sigma**2)), abs=0.03)
    ends = np.concatenate([z[:2000], z[-2000:]])  # the smoothing wraps: the same sd at the ends
    assert ends.std() == pytest.approx(0.7, rel=0.15)


def test_model_width_is_the_fwhm_in_kelvin_whatever_the_spacing():
    for spacing in (0.1, 0.25):
        T = np.arange(0, 20_000 * spacing, spacing)
        z = grain(gaussian_noise, 2.0)(T, 0.3, np.random.default_rng(2))  # FWHM 2 K
        s = 2.0 / FWHM_PER_SD / spacing  # sd in samples
        lag = int(2 * s)
        assert z.std() == pytest.approx(0.3, rel=0.05)
        assert autocorr(z, lag) == pytest.approx(np.exp(-lag**2 / (4 * s**2)), abs=0.04)


def test_a_kernel_below_one_point_leaves_the_noise():
    T = np.arange(0, 5000.0, 2.0)  # FWHM 0.2 K is 0.04 of a step: the kernel is one point
    z = grain(gaussian_noise, 0.2)(T, 1.0, np.random.default_rng(3))
    assert np.allclose(z, gaussian_noise(T, 1.0, np.random.default_rng(3)))


def test_scene_model_has_the_drawn_fwhm_and_keeps_the_sd():
    L = 0.02  # FWHM 2 K of the 100 K window
    for seed in range(3):
        s = make_plot(cfg_with([L, L]), seed)
        (c,) = s.curves
        assert s.runs["noise-grain"].values["length"] == [L]
        z = c.noise_values / c.noise_sd
        assert 0.7 < z.std() < 1.3  # 1001 points hold about 20 bumps
        T = np.arange(0, 400_000 * 0.1, 0.1)  # the scene's model on a long grid
        zz = c.noise_model(T, 1.0, np.random.default_rng(seed))
        sd = L * s.window.width / FWHM_PER_SD / 0.1  # samples
        lag = int(2 * sd)
        assert zz.std() == pytest.approx(1.0, rel=0.03)
        assert autocorr(zz, lag) == pytest.approx(np.exp(-lag**2 / (4 * sd**2)), abs=0.03)


def test_each_curve_draws_its_own_length_in_the_interval():
    with with_test_mutators() as cfg:
        cfg = cfg.only(["noise-grain", "test-curves"]).set("test-curves", k=[3, 3])
        cfg = cfg.set("noise-grain", length=[0.01, 0.04])
        for seed in range(4):
            lengths = make_plot(cfg, seed).runs["noise-grain"].values["length"]
            assert len(lengths) == 3 and len(set(lengths)) == 3 and all(0.01 <= v <= 0.04 for v in lengths)


def test_grain_sits_under_the_change_along_the_curve():
    """With both on, the strength multiplies the smoothed noise."""
    cfg = load().only(["noise-grain", "noise-along"]).set("noise-grain", length=[0.02, 0.02]).set(
        "noise-along", factor=[3, 3], length=[0.1, 0.1])
    for seed in range(3):
        only_grain = make_plot(cfg_with([0.02, 0.02]), seed).curves[0]
        s = make_plot(cfg, seed)
        (c,) = s.curves
        w, place = s.window, s.runs["noise-along"].values["place"][0]
        assert np.allclose(c.noise_values, only_grain.noise_values * envelope(c.T, w.start, w.width, place, 0.1, 3))


def test_points_are_on_the_drawn_line():
    cfg = cfg_with([0.007, 0.03]).set("base", noise="low")
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(8)) == 8


def test_limits():
    for bad in ([0, 0.1], [0.1, 1], [0.2, 0.1], [-0.1, 0.5]):
        with pytest.raises(ConfigError):
            cfg_with(bad)
    cfg_with([0.001, 0.999])
