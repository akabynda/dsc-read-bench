"""Item 55, x-name."""
import pytest

from dscgen import MUTATORS, ConfigError, load, make_plot

from .helpers_labels import probe, probing
from .helpers_pixels import check_on_ink

NAMES = MUTATORS["x-name"].params["name"].options


def test_the_drawn_label_holds_the_name_and_the_unit():
    seen = set()
    with probing() as cfg:
        for seed in range(40):
            s = make_plot(cfg(["x-name"]), seed)
            (name,) = s.runs["x-name"].values["name"]
            seen.add(name)
            assert probe(s)["xlabel"] == f"{name} ({s.units.x_unit})"
            base = make_plot(cfg([]), seed)
            assert probe(s)["ylabel"] == probe(base)["ylabel"]  # only the horizontal label changes
    assert seen == set(NAMES)


def test_a_narrowed_list_and_the_base_name():
    cfg = load().only(["x-name"]).set("x-name", name=["T"])
    assert {make_plot(cfg, s).spec.xlabel.name for s in range(4)} == {"T"}
    s = make_plot(cfg.set("x-name", name=["Temperature"]), 3)
    assert s.output == make_plot(load(), 3).output


def test_points_on_ink():
    for seed in range(4):
        assert check_on_ink(make_plot(load().only(["x-name"]).set("base", noise="low"), seed))


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        load().set("x-name", name=["Time"])
    with pytest.raises(ConfigError, match="non-empty list"):
        load().set("x-name", name=[])
