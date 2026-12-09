"""Item 118, plot-title-visible."""
import pytest

from dscgen import ConfigError, load, make_plot

from .helpers import with_test_mutators

MUT = "plot-title-visible"


def cfg_with(template, lines="one", words=("PET",), cfg=None, more=()):
    cfg = load() if cfg is None else cfg
    return (cfg.only([MUT, *more]).set(MUT, template=[template], lines=[lines])
            .update({"words": {"substances": list(words)}}))


def test_each_template():
    for seed in range(3):
        mass = make_plot(load(), seed).mass_mg
        expected = {"none": "", "DSC curve": "DSC curve", "DSC thermogram of {substance}": "DSC thermogram of PET",
                    "{substance}": "PET", "{substance}, {mass} mg": f"PET, {mass} mg",
                    "{substance}, {rate} K/min": "PET, 10 K/min"}
        for template, title in expected.items():
            s = make_plot(cfg_with(template), seed)
            assert s.title_text == title
            assert s.runs[MUT].values.get("substance", []) == (["PET"] if "{substance}" in template else [])


def test_two_lines():
    cases = {("DSC curve", "PET"): "DSC\ncurve", ("DSC thermogram of {substance}", "stearic acid"):
             "DSC thermogram\nof stearic acid", ("{substance}", "PET"): "PET", ("{substance}", "paraffin wax"):
             "paraffin\nwax", ("{substance}, {rate} K/min", "PET"): "PET,\n10 K/min"}
    for (template, word), title in cases.items():
        assert make_plot(cfg_with(template, "two", [word]), 1).title_text == title
    s = make_plot(cfg_with("{substance}, {mass} mg", "two"), 1)
    assert s.title_text == f"PET,\n{s.mass_mg} mg"


def test_masses_and_rates_of_several_curves_in_the_number_style():
    with with_test_mutators() as cfg:
        for seed in range(3):
            s = make_plot(cfg_with("{substance}, {mass} mg", cfg=cfg, more=["test-curves"])
                          .set("test-curves", k=[3, 3]), seed)
            masses = ", ".join(str(c.mass_mg) for c in s.curves)
            assert " ".join(s.title_text.split()) == f"PET, {masses} mg"
            s = make_plot(cfg_with("{substance}, {mass} mg", cfg=cfg, more=["test-curves", "test-numbers"])
                          .set("test-curves", k=[2, 2]), seed)
            masses = "; ".join(str(c.mass_mg).replace(".", ",") for c in s.curves)
            assert " ".join(s.title_text.split()) == f"PET, {masses} mg"
            s = make_plot(cfg_with("{substance}, {rate} K/min", cfg=cfg, more=["test-curves", "test-rates"])
                          .set("test-curves", k=[3, 3]), seed)
            assert " ".join(s.title_text.split()) == "PET, 5, 10, 15 K/min"


def test_no_title_gives_the_axes_its_room():
    for seed in range(3):
        top = make_plot(cfg_with("none"), seed).geometry["pos"]
        base = make_plot(load(), seed).geometry["pos"]
        assert top[1] + top[3] > base[1] + base[3] + 0.02


def test_substances_from_the_shared_list():
    words = ["alpha", "beta", "gamma"]
    seen = {make_plot(cfg_with("{substance}", words=words), seed).title_text for seed in range(15)}
    assert seen == set(words)


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        load().set(MUT, template=["{substance} DSC"])
    with pytest.raises(ConfigError, match="not among the options"):
        load().set(MUT, lines=["three"])
