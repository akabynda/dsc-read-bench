"""Item 141, tick-length; and the nine mutators of the tick group together."""
import pytest

from dscgen import ConfigError, PlotFailed, load, make_plot

from .test_mut_unit_at_end import PROBE, probed, with_probe
from .test_points import check_scene

KEY = "tick-length"
GROUP = ["unit-at-end", "y-numbers", "tick-step", "tick-start", "minor-ticks", "tick-direction", "tick-sides",
         "decimal-sign", KEY]


def test_major_ticks_have_the_drawn_length_and_minor_ticks_its_share():
    shares = []
    with with_probe() as cfg:
        cfg = cfg.set(KEY, length=[2, 9], minor_share=[0.2, 0.9]).set("base", style="printout")  # it draws minor ticks
        for style in ("printout",):
            for seed in range(24):
                s = probed(cfg.set("base", style=style), [KEY], seed)
                (length,), (share,) = s.runs[KEY].values["length"], s.runs[KEY].values["minor_share"]
                assert 2 <= length <= 9 and 0.2 <= share <= 0.9
                for name in ("x", "y"):
                    state = s.info["probe"]["main"][name]
                    assert state["length"] and state["minor_length"]
                    assert state["length"] == [pytest.approx(length)] * len(state["length"])
                    assert state["minor_length"] == [pytest.approx(length * share)] * len(state["minor_length"])
                shares.append(share)
    assert max(shares) - min(shares) > 0.3  # the share is drawn, not fixed


def test_the_base_lengths_are_replaced():
    with with_probe() as cfg:
        base = probed(cfg.set("base", style="printout"), [], 1).info["probe"]["main"]["x"]
        assert set(base["length"]) == {3.5} and set(base["minor_length"]) == {2.0}  # the was values


def test_every_axes_has_them():
    with with_probe() as cfg:
        cfg = cfg.only(["test-curves", "test-right-axis", "test-inset", KEY, PROBE.key]).set("base", style="printout")
        cfg = cfg.set("test-curves", k=[2, 2]).set(KEY, length=[6, 6], minor_share=[0.5, 0.5])
        s = make_plot(cfg, 2)
    assert set(s.info["probe"]) == {"main", "right", "inset"}
    for axes, state in s.info["probe"].items():
        for name in ("x", "y"):
            assert state[name]["length"] and set(state[name]["length"]) == {6.0}, (axes, name)
    for name in ("x", "y"):  # the printout style draws minor ticks on the main axes only
        assert s.info["probe"]["main"][name]["minor_length"] and set(s.info["probe"]["main"][name]["minor_length"]) == {3.0}


def test_limits():
    for bad in ({"length": [0, 5]}, {"length": [-1, 5]}, {"minor_share": [0, 0.5]}, {"minor_share": [0.5, 1.2]},
                {"length": [5, 3]}):
        with pytest.raises(ConfigError):
            load().set(KEY, **bad)
    assert load().set(KEY, length=[0.5, 0.5], minor_share=[1, 1]).get(KEY)["params"]["minor_share"]["value"] == [1, 1]


def test_off_is_the_base_and_points_stay_on_the_ink():
    for seed in range(4):
        assert make_plot(load().only([KEY]).set(KEY, p=0), seed).output == make_plot(load(), seed).output
    cfg = load().only([KEY]).set("base", noise="low")
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(12)) == 12


def test_the_tick_group_together_with_several_events_and_curves():
    """All nine on with event-number and curve-count: plots are made, points are on ink, only PlotFailed skips one."""
    cfg = load().only(GROUP + ["event-number", "curve-count"]).set("base", noise="low")
    cfg = cfg.set("event-number", count=[1, 3]).set("curve-count", count=[1, 3])
    made = points = 0
    for seed in range(24):
        try:
            s = make_plot(cfg, seed)
        except PlotFailed:
            continue
        made += 1
        points += check_scene(s)
        assert s.title_text and "." not in s.title_text
    assert made >= 20 and points > 20
