"""Item 60, unit-at-end."""
import pytest

from dscgen import MUTATORS, load, make_plot
from dscgen.mutator import Mutator

from .helpers_ticks import PROBE, probed, with_probe
from .test_points import check_scene

KEY = "unit-at-end"


def test_the_unit_follows_the_last_number_and_the_label_is_gone():
    units = set()
    with with_probe() as cfg:
        for seed in range(24):
            s, base = probed(cfg, [KEY], seed), probed(cfg, [], seed)
            x, bx = s.info["probe"]["main"]["x"], base.info["probe"]["main"]["x"]
            unit = s.units.x_unit
            units.add(unit)
            assert s.info["probe"]["main"]["xlabel"] == "" and bx["texts"] and base.info["probe"]["main"]["xlabel"]
            assert x["locs"] == bx["locs"] and x["texts"][:-1] == bx["texts"][:-1]  # the ticks are the base's
            assert x["texts"][-1] == f"{bx['texts'][-1]} {unit}"                      # the last number, then the unit
            assert s.info["probe"]["main"]["ylabel"] == base.info["probe"]["main"]["ylabel"]
            assert s.info["probe"]["main"]["y"]["texts"] == base.info["probe"]["main"]["y"]["texts"]
    assert units == {"°C", "K"}


def test_the_last_number_is_the_highest_one_inside_the_limits():
    with with_probe() as cfg:
        for seed in range(12):
            x = probed(cfg, [KEY], seed).info["probe"]["main"]["x"]
            marked = [i for i, t in enumerate(x["texts"]) if t.endswith(("°C", "K"))]
            assert marked == [len(x["texts"]) - 1] and x["locs"][-1] == max(x["locs"])


def test_the_unit_follows_other_axes_numbers_too():
    """A strip below the main axes, which shows its own x numbers: its last number has the unit as well."""
    with with_probe() as cfg:
        cfg = cfg.only(["test-curves", "test-strips", KEY, PROBE.key]).set("test-curves", k=[2, 2])
        s = make_plot(cfg, 3)
    lower = s.info["probe"]["lower"]["x"]
    assert lower["texts"][-1].endswith(s.units.x_unit) and not lower["texts"][0].endswith(s.units.x_unit)


def test_off_is_the_base():
    cfg = load().only([KEY]).set(KEY, p=0)
    for seed in range(4):
        assert make_plot(cfg, seed).output == make_plot(load(), seed).output


def test_points_stay_on_the_drawn_ink():
    cfg = load().only([KEY]).set("base", noise="low")
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(12)) == 12


def test_the_config_takes_no_parameters():
    with pytest.raises(Exception, match="unknown settings"):
        load().set(KEY, unit="K")


def _custom_lower(scene, m):
    from matplotlib.ticker import FuncFormatter
    scene.on("draw_curves", lambda scene, fig, axes: axes["lower"].xaxis.set_major_formatter(
        FuncFormatter(lambda v, pos: f"<{v:g}>")))


def test_a_custom_formatter_on_another_axes_stays_and_its_own_label_goes():
    custom = Mutator(9109, "test-custom-lower", "draw", {}, _custom_lower)
    with with_probe() as cfg:
        MUTATORS[custom.key] = custom
        try:
            cfg = cfg.update({"mutators": {custom.key: {"on": False, "p": 1}}})
            cfg = cfg.only(["test-curves", "test-strips", custom.key, PROBE.key]).set("test-curves", k=[2, 2])
            before = make_plot(cfg, 3).info["probe"]["lower"]
            plot = make_plot(cfg.only(list(cfg.on_keys()) + [KEY]), 3)
            after, unit = plot.info["probe"]["lower"], plot.units.x_unit
        finally:
            MUTATORS.pop(custom.key, None)
    texts = after["x"]["texts"]
    assert texts[:-1] == before["x"]["texts"][:-1] and all(t.startswith("<") for t in texts)  # the custom texts stay
    assert texts[-1] == f"{before['x']['texts'][-1]} {unit}"
    assert after["xlabel"] == ""


def test_an_inset_about_something_else_keeps_its_label_and_numbers():
    with with_probe() as cfg:
        cfg = cfg.only(["test-inset", PROBE.key])
        base = make_plot(cfg, 2).info["probe"]["inset"]
        s = make_plot(cfg.only(["test-inset", KEY, PROBE.key]), 2)
    inset = s.info["probe"]["inset"]  # the test inset draws a decoration line, not a curve
    assert inset["x"]["texts"] == base["x"]["texts"] and not any(t.endswith((" °C", " K")) for t in inset["x"]["texts"])
    assert inset["xlabel"] == base["xlabel"]
    assert s.info["probe"]["main"]["x"]["texts"][-1].endswith(s.units.x_unit)
