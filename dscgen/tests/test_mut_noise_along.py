"""Item 24, noise-along."""
import numpy as np
import pytest

from dscgen import ConfigError, load, make_plot
from dscgen.mutators.noise_along import envelope, transition

from .helpers import with_test_mutators
from .test_points import check_scene


def cfg_with(factor, length):
    return load().only(["noise-along"]).set("noise-along", factor=factor, length=length)


def env_of(s, c, i=0):
    """The envelope of curve i of the scene, from the values the mutator recorded."""
    v = s.runs["noise-along"].values
    w = s.window
    return envelope(c.T, w.start, w.width, v["place"][i], v["length"][i], v["factor"][i], c.direction)


def test_transition_is_smooth_between_zero_and_one():
    T = np.linspace(0, 100, 1001)
    S = transition(T, 30, 20)
    assert S[T <= 30].max() == 0 and S[T >= 50].min() == 1 and S[400] == pytest.approx(0.5)
    assert np.all(np.diff(S) >= 0)
    assert np.abs(np.diff(S)).max() < 0.2  # no jump
    assert np.allclose(envelope(T, 0, 100, 0.3, 0.2, 4), 1 + 3 * S)


def test_envelope_runs_along_the_recording():
    T = np.linspace(0, 100, 1001)
    heat, cool = envelope(T, 0, 100, 0.3, 0.2, 4), envelope(T, 0, 100, 0.3, 0.2, 4, "cooling")
    assert np.allclose(cool, heat[::-1])  # cooling counts from the right (hot) end
    assert cool[T >= 70].max() == 1 and cool[T <= 50].min() == 4 and cool[1000] == 1


def test_noise_is_the_base_noise_times_the_envelope():
    for seed in range(4):
        base = make_plot(load(), seed).curves[0]
        s = make_plot(cfg_with([3, 3], [0.1, 0.1]), seed)
        (c,) = s.curves
        assert 0 <= s.runs["noise-along"].values["place"][0] <= 1
        assert np.allclose(c.noise_values, base.noise_values * env_of(s, c))
        assert c.noise_sd == base.noise_sd  # the curve's own sd is the base one; the model carries the change


def pooled_ratio(factor, seeds, cooling=False):
    """sd of the noise after the transition over sd before it in recording order, pooled over plots (of the last curve
    of plots with two curves when `cooling`: the test mutator records it on cooling)."""
    before, after = [], []
    with with_test_mutators() as cfg:
        cfg = cfg.only(["noise-along"] + (["test-curves", "test-direction"] if cooling else []))
        cfg = cfg.set("noise-along", factor=[factor, factor], length=[0.05, 0.05])
        if cooling:
            cfg = cfg.set("test-curves", k=[2, 2])
        for seed in seeds:
            s = make_plot(cfg, seed)
            i = len(s.curves) - 1
            c, v, w = s.curves[i], s.runs["noise-along"].values, s.window
            assert c.direction == ("cooling" if cooling else "heating")
            z = c.noise_values / c.noise_sd
            run = (w.start + w.width - c.T) if cooling else (c.T - w.start)  # distance along the recording
            t0 = v["place"][i] * w.width
            before.append(z[run < t0])
            after.append(z[run > t0 + 0.05 * w.width])
    return np.concatenate(after).std() / np.concatenate(before).std()


@pytest.mark.parametrize("kappa", [4.0, 0.25])
def test_sd_ratio_after_over_before_is_the_factor(kappa):
    assert pooled_ratio(kappa, range(14)) == pytest.approx(kappa, rel=0.1)


def test_on_cooling_the_transition_runs_from_the_hot_end():
    assert pooled_ratio(4.0, range(14), cooling=True) == pytest.approx(4.0, rel=0.1)
    # the envelope itself: 1 at the hot (right) end, the full factor at the left end unless the transition runs past it
    with with_test_mutators() as cfg:
        cfg = cfg.only(["noise-along", "test-curves", "test-direction"]).set("test-curves", k=[2, 2])
        cfg = cfg.set("noise-along", factor=[4, 4], length=[0.05, 0.05])
        s = make_plot(cfg, 3)
        c = s.curves[1]
        place = s.runs["noise-along"].values["place"][1]
        assert env_of(s, c, 1)[-1] == 1 and (place + 0.05 <= 1) == (env_of(s, c, 1)[0] == pytest.approx(4))
        assert s.curves[0].direction == "heating" and env_of(s, s.curves[0], 0)[0] == 1


def test_factor_one_is_the_base_noise():
    for seed in range(3):
        base = make_plot(load(), seed).curves[0]
        assert np.array_equal(make_plot(cfg_with([1, 1], [0.1, 0.1]), seed).curves[0].noise_values, base.noise_values)


def test_each_curve_has_its_own_numbers():
    with with_test_mutators() as cfg:
        cfg = cfg.only(["noise-along", "test-curves"]).set("test-curves", k=[3, 3])
        cfg = cfg.set("noise-along", factor=[0.5, 3], length=[0.05, 0.3])
        for seed in range(4):
            s = make_plot(cfg, seed)
            v = s.runs["noise-along"].values
            assert len(s.curves) == 3 and len(v["factor"]) == len(v["length"]) == len(v["place"]) == 3
            assert len(set(v["factor"])) == 3 and all(0.5 <= x <= 3 for x in v["factor"])
            assert all(0.05 <= x <= 0.3 for x in v["length"])


def test_points_are_on_the_drawn_line():
    cfg = cfg_with([0.5, 2], [0.05, 0.2]).set("base", noise="low")
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(8)) == 8


def test_limits():
    for factor in ([0, 2], [-1, 2], [3, 1]):
        with pytest.raises(ConfigError):
            cfg_with(factor, [0.1, 0.2])
    for length in ([0, 0.2], [0.1, 1], [0.1, 1.5]):
        with pytest.raises(ConfigError):
            cfg_with([1, 2], length)
    cfg_with([0.001, 100], [0.001, 0.999])
