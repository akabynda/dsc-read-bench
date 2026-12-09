"""Item 72, minor-ticks."""
import numpy as np
import pytest

from dscgen import ConfigError, load, make_plot

from .test_mut_unit_at_end import PROBE, probed, with_probe
from .test_points import check_scene

KEY = "minor-ticks"


def minors_between(state):
    """Minor ticks strictly between each two neighbouring major ticks inside the view."""
    locs, minor = np.array(state["locs"]), np.array(state["minor_locs"])
    return [int(((minor > a + 1e-9) & (minor < b - 1e-9)).sum()) for a, b in zip(locs[:-1], locs[1:])]


def test_each_axis_has_the_drawn_number_between_its_major_ticks():
    seen = set()
    with with_probe() as cfg:
        cfg = cfg.set(KEY, minor=[0, 4])
        for style in ("plain", "printout", "report"):
            for seed in range(10):
                s = probed(cfg.set("base", style=style), [KEY], seed)
                for name, n in zip(("x", "y"), s.runs[KEY].values["minor"]):
                    state = s.info["probe"]["main"][name]
                    assert set(minors_between(state)) == {n}, (style, seed, name, n)
                    assert all(a for a, _ in state["minor_marks"])
                    seen.add(n)
    assert seen == {0, 1, 2, 3, 4}


def test_zero_removes_the_minor_ticks_the_style_draws():
    with with_probe() as cfg:
        base = probed(cfg.set("base", style="printout"), [], 3).info["probe"]["main"]["x"]
        assert len(base["minor_locs"]) > 0  # the printout style draws them
        s = probed(cfg.set("base", style="printout").set(KEY, minor=[0, 0]), [KEY], 3)
        assert s.info["probe"]["main"]["x"]["minor_locs"] == [] and s.info["probe"]["main"]["y"]["minor_locs"] == []


def test_the_plain_style_has_none_and_gets_them():
    with with_probe() as cfg:
        cfg = cfg.set("base", style="plain")
        assert probed(cfg, [], 3).info["probe"]["main"]["x"]["minor_locs"] == []
        s = probed(cfg.set(KEY, minor=[3, 3]), [KEY], 3)
        assert set(minors_between(s.info["probe"]["main"]["x"])) == {3}


def test_every_axes_draws_its_own_and_a_shared_axis_takes_the_first_ones():
    with with_probe() as cfg:
        cfg = cfg.only(["test-curves", "test-right-axis", KEY, PROBE.key]).set("test-curves", k=[2, 2]).set(KEY, minor=[0, 4])
        different = 0
        for seed in range(12):
            s = make_plot(cfg, seed)
            main, right = s.info["probe"]["main"], s.info["probe"]["right"]
            drawn = s.runs[KEY].values["minor"]
            assert len(drawn) == 3  # x (shared), y, the right y
            assert set(minors_between(main["x"])) == {drawn[0]} and set(minors_between(right["x"])) == {drawn[0]}
            assert set(minors_between(main["y"])) == {drawn[1]} and set(minors_between(right["y"])) == {drawn[2]}
            different += drawn[1] != drawn[2]
    assert different > 0


def test_the_places_follow_the_major_ticks_of_tick_step():
    with with_probe() as cfg:
        for seed in range(6):
            s = probed(cfg.set(KEY, minor=[2, 2]), ["tick-step", KEY], seed)
            for name in ("x", "y"):
                state = s.info["probe"]["main"][name]
                assert set(minors_between(state)) == {2}
                gaps = np.diff(sorted(state["locs"] + state["minor_locs"]))
                assert np.allclose(gaps, np.diff(state["locs"])[0] / 3)  # three equal parts


def test_limits():
    for bad in ([-1, 3], [3, 1], [1.5, 3]):
        with pytest.raises(ConfigError):
            load().set(KEY, minor=bad)
    assert load().set(KEY, minor=[0, 0]).get(KEY)["params"]["minor"]["value"] == [0, 0]


def test_off_is_the_base_and_points_stay_on_the_ink():
    for seed in range(4):
        assert make_plot(load().only([KEY]).set(KEY, p=0), seed).output == make_plot(load(), seed).output
    cfg = load().only([KEY]).set("base", noise="low")
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(12)) == 12
