"""Item 57, unit-separator."""
import pytest

from dscgen import ConfigError, load, make_plot

from .helpers_labels import probe, probing
from .helpers_pixels import check_on_ink

SIGNS = {"round brackets": "{name} ({unit})", "square brackets": "{name} [{unit}]", "slash": "{name}/{unit}",
         "comma": "{name}, {unit}", "word in": "{name} in {unit}"}


def test_both_axes_label_their_unit_with_the_drawn_sign():
    with probing() as cfg:
        for sign, template in SIGNS.items():
            for seed in range(8):
                s = make_plot(cfg(["unit-separator"], **{"unit-separator": {"sign": [sign]}}), seed)
                exo = "exo up" if s.units.exo_up else "exo down"
                assert probe(s)["xlabel"] == template.format(name="Temperature", unit=s.units.x_unit)
                assert probe(s)["ylabel"] == template.format(name="Heat flow", unit=s.units.y_unit) + f", {exo}"


def test_all_signs_are_drawn_and_base_is_round_brackets():
    seen = {make_plot(load().only(["unit-separator"]), s).runs["unit-separator"].values["sign"][0] for s in range(40)}
    assert seen == set(SIGNS)
    cfg = load().only(["unit-separator"]).set("unit-separator", sign=["round brackets"])
    assert make_plot(cfg, 5).output == make_plot(load(), 5).output


def test_with_a_name_unit_and_no_unit():
    with probing() as cfg:
        s = make_plot(cfg(["unit-separator", "y-title-visible", "x-name"],
                          **{"unit-separator": {"sign": ["comma"]}, "y-title-visible": {"shown": ["name only"]},
                             "x-name": {"name": ["T"]}}), 2)
        assert probe(s)["xlabel"] == f"T, {s.units.x_unit}" and "," in probe(s)["ylabel"]
        assert probe(s)["ylabel"].count(",") == 1  # no unit: the sign does not appear


def test_points_on_ink():
    for sign in SIGNS:
        assert check_on_ink(make_plot(load().only(["unit-separator"]).set("unit-separator", sign=[sign])
                                      .set("base", noise="low"), 1))


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        load().set("unit-separator", sign=["braces"])
