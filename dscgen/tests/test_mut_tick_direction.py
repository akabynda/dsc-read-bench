"""Item 73, tick-direction."""
import pytest

from dscgen import ConfigError, load, make_plot

from .test_mut_unit_at_end import PROBE, probed, with_probe
from .test_points import check_scene

KEY = "tick-direction"


def test_each_axis_has_its_drawn_direction_on_major_and_minor_ticks():
    seen = {"x": set(), "y": set()}
    differing = 0
    with with_probe() as cfg:
        for style in ("plain", "printout", "report"):
            for seed in range(12):
                s = probed(cfg.set("base", style=style), [KEY], seed)
                x_dir, y_dir = s.runs[KEY].values["direction"]
                differing += x_dir != y_dir
                for name, want in (("x", x_dir), ("y", y_dir)):
                    state = s.info["probe"]["main"][name]
                    assert set(state["direction"]) == {want}
                    if style == "printout":  # the style draws minor ticks
                        assert state["minor_locs"] and set(state["minor_direction"]) == {want}
                    seen[name].add(want)
    assert seen == {"x": {"out", "in", "inout"}, "y": {"out", "in", "inout"}} and differing > 0


def test_the_style_in_direction_is_replaced():
    with with_probe() as cfg:
        cfg = cfg.set("base", style="printout").set(KEY, direction=["out"])
        assert set(probed(cfg, [], 2).info["probe"]["main"]["x"]["direction"]) == {"in"}
        s = probed(cfg, [KEY], 2)
        assert set(s.info["probe"]["main"]["x"]["direction"]) == {"out"}


def test_every_axes_is_covered_and_a_shared_axis_takes_the_first_direction():
    with with_probe() as cfg:
        cfg = cfg.only(["test-curves", "test-right-axis", "test-inset", KEY, PROBE.key]).set("test-curves", k=[2, 2])
        for seed in range(8):
            s = make_plot(cfg, seed)
            drawn = s.runs[KEY].values["direction"]
            probe = s.info["probe"]
            assert len(drawn) == 5  # x: main (shared with the right axis), inset; y: main, right, inset
            want = {("main", "x"): drawn[0], ("right", "x"): drawn[0], ("inset", "x"): drawn[1],
                    ("main", "y"): drawn[2], ("right", "y"): drawn[3], ("inset", "y"): drawn[4]}
            for (axes, name), d in want.items():
                assert set(probe[axes][name]["direction"]) == {d}, (seed, axes, name)


def test_limits():
    for bad in (["sideways"], [], ["in", "up"]):
        with pytest.raises(ConfigError):
            load().set(KEY, direction=bad)
    cfg = load().only([KEY]).set(KEY, direction=["in"])
    assert {make_plot(cfg, s).runs[KEY].values["direction"][0] for s in range(3)} == {"in"}


def test_off_is_the_base_and_points_stay_on_the_ink():
    for seed in range(4):
        assert make_plot(load().only([KEY]).set(KEY, p=0), seed).output == make_plot(load(), seed).output
    cfg = load().only([KEY]).set("base", noise="low")
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(12)) == 12
