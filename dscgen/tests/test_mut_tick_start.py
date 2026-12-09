"""Item 70, tick-start."""
import csv
import math

import numpy as np
import pytest

from dscgen import ConfigError, generate, load, make_plot

from .test_mut_tick_step import is_round
from .test_mut_unit_at_end import PROBE, probed, with_probe
from .test_points import check_scene

KEY = "tick-start"


def number(text):
    return float(text.replace("−", "-").replace(",", "."))


def phase(locs):
    """The ticks' place in shares of their step: the same for every tick."""
    step = np.diff(locs)[0]
    shares = np.mod(np.asarray(locs) / step, 1.0)
    return step, shares


def test_every_tick_is_moved_by_the_drawn_share_of_the_step():
    seen = {"x": set(), "y": set()}
    with with_probe() as cfg:
        for seed in range(30):
            s = probed(cfg, [KEY], seed)
            drawn = s.runs[KEY].values["shift"]
            assert len(drawn) == 2  # one per axis
            for name, share in zip(("x", "y"), drawn):
                state = s.info["probe"]["main"][name]
                step, shares = phase(state["locs"])
                assert np.allclose(np.diff(state["locs"]), step) and is_round(step)  # a step as matplotlib's own
                assert np.allclose(np.minimum(shares, 1 - shares), min(share, 1 - share), atol=1e-9)
                assert np.allclose(shares, share, atol=1e-9)
                assert state["view"][0] - 1e-9 <= state["locs"][0] < state["view"][0] + step + 1e-9  # none missing
                assert state["locs"][-1] > state["view"][1] - step - 1e-9
                seen[name].add(share)
    assert seen == {"x": {0.25, 0.5, 0.75}, "y": {0.25, 0.5, 0.75}}


def test_the_numbers_are_the_new_places():
    with with_probe() as cfg:
        for seed in range(12):
            s = probed(cfg, [KEY], seed)
            for name in ("x", "y"):
                state = s.info["probe"]["main"][name]
                if "e" in "".join(state["texts"]) or s.geometry["y_offset_text"]:
                    continue  # numbers written with an offset
                # matplotlib's own rounding of tick numbers: within 1e-3 of the range of the ticks
                tol = 1e-3 * (state["locs"][-1] - state["locs"][0])
                assert [number(t) for t in state["texts"]] == pytest.approx(state["locs"], rel=0, abs=tol)


def test_the_step_is_the_one_tick_step_drew():
    with with_probe() as cfg:
        cfg = cfg.set("tick-step", ticks=[4, 9])
        for seed in range(10):
            s = probed(cfg, ["tick-step", KEY], seed)
            for name in ("x", "y"):
                step, _ = phase(s.info["probe"]["main"][name]["locs"])
                assert step == pytest.approx(s.runs["tick-step"].values[f"step_{name}"][0])


def test_the_right_axis_and_the_shared_x_axis():
    with with_probe() as cfg:
        cfg = cfg.only(["test-curves", "test-right-axis", KEY, PROBE.key]).set("test-curves", k=[2, 2])
        for seed in range(6):
            s = make_plot(cfg, seed)
            main, right = s.info["probe"]["main"], s.info["probe"]["right"]
            assert len(s.runs[KEY].values["shift"]) == 3  # x (shared), y, right y
            assert right["x"]["locs"] == main["x"]["locs"]
            share = s.runs[KEY].values["shift"][2]
            assert np.allclose(phase(right["y"]["locs"])[1], share, atol=1e-9)


def test_the_limits_and_the_columns(tmp_path):
    with with_probe() as cfg:
        cfg = cfg.only([KEY])
        out = generate(cfg, 5, 20, tmp_path / "set")
        plots = [probed(cfg, [KEY], seed) for seed in range(20, 25)]
    rows = {int(r["seed"]): r for r in csv.DictReader(open(out / "labels.csv", encoding="utf-8"))}
    for s in plots:
        base = make_plot(load(), s.seed)
        assert s.geometry["xlim"] == base.geometry["xlim"] and s.geometry["ylim"] == base.geometry["ylim"]
        for name in ("x", "y"):
            assert float(rows[s.seed][f"{name}_step"]) == pytest.approx(phase(s.info["probe"]["main"][name]["locs"])[0])


def test_limits_of_the_shift():
    for bad in ([0.3], [0.5, 1.0], [], [0]):
        with pytest.raises(ConfigError):
            load().set(KEY, shift=bad)
    assert load().set(KEY, shift=[0.5]).get(KEY)["params"]["shift"]["value"] == [0.5]
    cfg = load().only([KEY]).set(KEY, shift=[0.5])
    assert {make_plot(cfg, s).runs[KEY].values["shift"][0] for s in range(3)} == {0.5}


def test_off_is_the_base_and_points_stay_on_the_ink():
    for seed in range(4):
        assert make_plot(load().only([KEY]).set(KEY, p=0), seed).output == make_plot(load(), seed).output
    cfg = load().only([KEY]).set("base", noise="low")
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(12)) == 12


def test_the_locator_gives_the_places_of_the_item_example():
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    from dscgen.mutators.tick_start import ShiftedLocator
    fig, ax = plt.subplots()
    try:
        ax.set_xlim(0, 200)
        ax.xaxis.set_major_locator(ShiftedLocator(MultipleLocator(50), 0.5))
        assert [v for v in ax.get_xticks() if 0 <= v <= 200] == [25, 75, 125, 175]
        ax.xaxis.set_major_locator(ShiftedLocator(MultipleLocator(50), 0.25))
        assert [v for v in ax.get_xticks() if 0 <= v <= 200] == [12.5, 62.5, 112.5, 162.5]
    finally:
        plt.close(fig)
