"""Item 69, tick-step."""
import csv
import math

import numpy as np
import pytest

from dscgen import ConfigError, generate, load, make_plot
from dscgen.mutators.tick_step import round_steps, tick_count

from .test_mut_unit_at_end import PROBE, probed, with_probe
from .test_points import check_scene

KEY = "tick-step"


def cfg_with(a, b, **base):
    cfg = load().only([KEY]).set(KEY, ticks=[a, b])
    return cfg.set("base", **base) if base else cfg


def is_round(step):
    mantissa = step / 10 ** math.floor(math.log10(step) + 1e-9)
    return any(math.isclose(mantissa, d, rel_tol=1e-9) for d in (1, 2, 2.5, 5))


def test_round_steps_against_known_answers():
    # floor(span / step) must lie in [A, B - 1]: 10, 5, 4 and 2 for the steps 10, 20, 25 and 50
    assert round_steps(0, 100, 3, 12) == [10, 20, 25]
    assert round_steps(0, 100, 5, 6) == [20]
    assert round_steps(0, 100, 7, 12) == [10]
    assert tick_count(25, 0, 100) == 5 and tick_count(20, 0, 100) == 6 and tick_count(10, -5, 105) == 11


def test_round_steps_follow_the_interval():
    for lo, hi in ((95.0, 205.0), (-6.7, 2.3), (0.0012, 0.0031), (373.2, 478.1)):
        for a, b in ((2, 4), (3, 12), (8, 16), (20, 40)):
            options = round_steps(lo, hi, a, b)
            assert options and all(is_round(s) and a <= tick_count(s, lo, hi) <= b for s in options)


def test_the_count_stays_in_the_interval_whatever_the_shift():
    for lo, hi in ((95.0, 205.0), (-6.7, 2.3), (0.0012, 0.0031), (373.2, 478.1), (0.0, 100.0)):
        for a, b in ((2, 4), (3, 12), (5, 10)):
            options = round_steps(lo, hi, a, b)
            assert options
            for step in options:
                for share in (0, 0.25, 0.5, 0.75):
                    n = tick_count(step, lo - share * step, hi - share * step)  # the shifted ticks, counted unshifted
                    assert a <= n <= b, (lo, hi, a, b, step, share)


def test_with_tick_start_the_count_is_always_in_the_interval():
    with with_probe() as cfg:
        for a, b in ((2, 4), (3, 12)):
            for seed in range(40):
                s = probed(cfg.set(KEY, ticks=[a, b]), [KEY, "tick-start"], seed)
                for name in ("x", "y"):
                    state = s.info["probe"]["main"][name]
                    assert a <= len(state["locs"]) <= b, (a, b, seed, name, state["locs"])


def test_every_axis_has_a_round_step_and_a_count_inside_the_interval():
    seen = {"x": set(), "y": set()}
    with with_probe() as cfg:
        for a, b in ((3, 6), (5, 12), (2, 4)):
            for seed in range(14):
                s = probed(cfg.set(KEY, ticks=[a, b]), [KEY], seed)
                for name in ("x", "y"):
                    state = s.info["probe"]["main"][name]
                    step = np.diff(state["locs"])
                    assert a <= len(state["locs"]) <= b, (a, b, seed, name, state["locs"])
                    assert np.allclose(step, step[0]) and is_round(step[0])
                    assert s.runs[KEY].values[f"step_{name}"] == [pytest.approx(step[0])]
                    seen[name].add((a, b, round(step[0] / 10 ** math.floor(math.log10(step[0])), 2)))
    assert len({m for *_, m in seen["x"]}) >= 3 and len({m for *_, m in seen["y"]}) >= 3  # the steps vary


def test_the_two_axes_and_every_axes_draw_their_own_step():
    with with_probe() as cfg:
        cfg = cfg.only(["test-curves", "test-right-axis", KEY, PROBE.key]).set("test-curves", k=[2, 2]).set(KEY, ticks=[3, 10])
        different = 0
        for seed in range(10):
            s = make_plot(cfg, seed)
            main, right = s.info["probe"]["main"], s.info["probe"]["right"]
            for state in (main["x"], main["y"], right["y"]):
                assert 3 <= len(state["locs"]) <= 10 and is_round(np.diff(state["locs"])[0])
            assert right["x"]["locs"] == main["x"]["locs"]  # the twin shares the x axis
            different += len(main["y"]["locs"]) != len(right["y"]["locs"])
    assert different > 0


def test_the_limits_and_the_curve_stay_the_base():
    for seed in range(6):
        s, base = make_plot(cfg_with(3, 12), seed), make_plot(load(), seed)
        assert s.geometry["xlim"] == base.geometry["xlim"] and s.geometry["ylim"] == base.geometry["ylim"]
        assert np.array_equal(s.curves[0].clean, base.curves[0].clean)


def test_the_label_columns_carry_the_drawn_steps(tmp_path):
    with with_probe() as cfg:
        cfg = cfg.only([KEY]).set(KEY, ticks=[4, 9])
        out = generate(cfg, 6, 40, tmp_path / "set")
        plots = [probed(cfg, [KEY], seed) for seed in range(40, 46)]
    rows = {int(r["seed"]): r for r in csv.DictReader(open(out / "labels.csv", encoding="utf-8"))}
    for s in plots:
        probe = s.info["probe"]["main"]
        for name in ("x", "y"):
            assert float(rows[s.seed][f"{name}_step"]) == pytest.approx(np.diff(probe[name]["locs"])[0])
            assert float(rows[s.seed][f"{name}_step"]) == pytest.approx(s.runs[KEY].values[f"step_{name}"][0])


def test_the_limits_of_the_interval():
    for bad in ([1, 4], [3, 5], 3, [2, 3], [4, 2]):
        with pytest.raises(ConfigError):
            load().set(KEY, ticks=bad)
    assert load().set(KEY, ticks=[2, 4]).get(KEY)["params"]["ticks"]["value"] == [2, 4]


def test_a_narrow_interval_still_makes_plots_or_is_skipped_by_plotfailed():
    from dscgen import PlotFailed
    made = 0
    for seed in range(20):
        try:
            make_plot(cfg_with(2, 4), seed)
            made += 1
        except PlotFailed:
            pass
    assert made >= 18


def test_off_is_the_base_and_points_stay_on_the_ink():
    for seed in range(4):
        assert make_plot(cfg_with(3, 12).set(KEY, p=0), seed).output == make_plot(load(), seed).output
    assert sum(check_scene(make_plot(cfg_with(3, 12, noise="low"), seed)) for seed in range(12)) == 12
