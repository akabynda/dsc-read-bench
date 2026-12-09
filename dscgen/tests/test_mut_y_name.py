"""Item 54, y-name."""
import pytest

from dscgen import MUTATORS, ConfigError, load, make_plot

NAMES = MUTATORS["y-name"].params["name"].options


def test_the_name_replaces_heat_flow_only():
    seen = set()
    for seed in range(40):
        s = make_plot(load().only(["y-name"]), seed)
        (name,) = s.runs["y-name"].values["name"]
        seen.add(name)
        exo = "exo up" if s.knobs["convention"] == "exo_up" else "exo down"
        assert s.spec.ylabel.text() == f"{name} ({s.units.y_unit}), {exo}"
        base = make_plot(load(), seed)
        assert (s.output == base.output) == (name == "Heat flow")  # only the label changes
        assert s.spec.xlabel.text() == base.spec.xlabel.text() and s.spec.title == base.spec.title
    assert seen == set(NAMES)


def test_a_narrowed_list():
    cfg = load().only(["y-name"]).set("y-name", name=["dq/dt"])
    assert {make_plot(cfg, s).spec.ylabel.name for s in range(5)} == {"dq/dt"}


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        load().set("y-name", name=["Heat flux"])
    with pytest.raises(ConfigError, match="non-empty list"):
        load().set("y-name", name=[])
