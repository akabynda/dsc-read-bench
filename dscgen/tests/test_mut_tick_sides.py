"""Item 74, tick-sides."""
import pytest

from dscgen import ConfigError, load, make_plot

from .test_mut_unit_at_end import PROBE, probed, with_probe
from .test_points import check_scene

KEY = "tick-sides"
T, F = True, False
# marks on (bottom, top) of the x axis and (left, right) of the y axis, for an axes whose numbers are left and bottom
EXPECTED = {"left and bottom": ((T, F), (T, F)), "all four": ((T, T), (T, T)),
            "bottom only": ((T, F), (F, F)), "none": ((F, F), (F, F))}


def test_every_option_puts_the_ticks_on_its_sides_and_leaves_the_numbers():
    with with_probe() as cfg:
        for option, (x_marks, y_marks) in EXPECTED.items():
            for style in ("plain", "printout", "report"):
                cfg_o = cfg.set("base", style=style).set(KEY, sides=[option])
                s, base = probed(cfg_o, [KEY], 4), probed(cfg_o, [], 4)
                for name, want in (("x", x_marks), ("y", y_marks)):
                    state = s.info["probe"]["main"][name]
                    assert set(state["marks"]) == {want}, (option, style, name)
                    if style == "printout":  # the style draws minor ticks
                        assert state["minor_marks"] and set(state["minor_marks"]) == {want}, (option, name)
                    assert state["numbers_shown"] == base.info["probe"]["main"][name]["numbers_shown"]
                    assert state["texts"] == base.info["probe"]["main"][name]["texts"]


def test_the_choice_is_drawn_once_from_the_list():
    seen = set()
    with with_probe() as cfg:
        for seed in range(30):
            s = probed(cfg, [KEY], seed)
            (option,) = s.runs[KEY].values["sides"]
            seen.add(option)
            main = s.info["probe"]["main"]
            assert (set(main["x"]["marks"]), set(main["y"]["marks"])) == tuple({m} for m in EXPECTED[option])
    assert seen == set(EXPECTED)


def test_a_right_axis_counts_its_right_side_as_its_left():
    with with_probe() as cfg:
        cfg = cfg.only(["test-curves", "test-right-axis", KEY, PROBE.key]).set("test-curves", k=[2, 2])
        for option, (x_marks, y_marks) in EXPECTED.items():
            s = make_plot(cfg.set(KEY, sides=[option]), 5)
            probe = s.info["probe"]
            # each y side holds one axes' numbers, so with all four every axes keeps only its own side
            main_y = (T, F) if option in ("left and bottom", "all four") else (F, F)
            right = (F, T) if option in ("left and bottom", "all four") else (F, F)
            assert set(probe["main"]["y"]["marks"]) == {main_y} and set(probe["right"]["y"]["marks"]) == {right}, option
            assert set(probe["main"]["x"]["marks"]) == {x_marks}
            assert probe["right"]["y"]["numbers_shown"] == [(F, T)] * len(probe["right"]["y"]["marks"])


def test_limits():
    for bad in (["top"], [], ["left"]):
        with pytest.raises(ConfigError):
            load().set(KEY, sides=bad)


def test_off_is_the_base_and_points_stay_on_the_ink():
    for seed in range(4):
        assert make_plot(load().only([KEY]).set(KEY, p=0), seed).output == make_plot(load(), seed).output
    cfg = load().only([KEY]).set("base", noise="low")
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(12)) == 12


def _twin_of_the_upper_strip(scene, m):
    scene.on("draw_axes", lambda scene, fig, axes: scene.register_axes("right", axes["main"].twinx()))


def test_a_twin_of_one_strip_does_not_take_the_other_strips_right_side():
    from dscgen import MUTATORS
    from dscgen.mutator import Mutator
    twin = Mutator(9111, "test-twin-upper", "draw", {}, _twin_of_the_upper_strip)
    with with_probe() as cfg:
        MUTATORS[twin.key] = twin
        try:
            cfg = cfg.update({"mutators": {twin.key: {"on": False, "p": 1}}})
            cfg = cfg.only(["test-curves", "test-strips", twin.key, KEY, PROBE.key]).set("test-curves", k=[2, 2])
            s = make_plot(cfg.set(KEY, sides=["all four"]), 3)
        finally:
            MUTATORS.pop(twin.key, None)
    probe = s.info["probe"]
    assert set(probe["main"]["y"]["marks"]) == {(T, F)} and set(probe["right"]["y"]["marks"]) == {(F, T)}
    assert set(probe["lower"]["y"]["marks"]) == {(T, T)}  # no twin in its box: both sides
