"""Calibrations and unrounded heat values in the event table and plot record."""
from copy import deepcopy

import pytest

from dscgen import MUTATORS, labels, load, make_plot
from dscgen.draw import Title
from dscgen.numbers import NumberStyle

MASS = "{substance}, {mass} mg"
RATE = "{substance}, {rate} K/min"


def config(template=None, word="Al", lines="one", extra=()):
    keys = [*extra] if template is None else ["plot-title-visible", *extra]
    cfg = load().only(keys).set("base", event="melting", units="C_mW", noise="low", style="plain")
    if template is not None:
        cfg = cfg.set("plot-title-visible", template=template, lines=lines)
    return cfg.update({"words": {"substances": [word]}})


def rows(scene):
    return labels.rows(scene, "test" + scene.image.ext, labels.columns(MUTATORS))


def check_heat(scene):
    row, = rows(scene)
    curve, = labels.record(scene, row["path"])["curves"]
    event, = curve["events"]
    original, = scene.curves[0].drawn_events
    assert original.truth["dH"] == event["truth"]["dH"] == row["dH"] is not None
    assert original.truth["peak_C"] == row["peak_C"] and original.plot_points["peak"][1] == row["event_y"]
    for field in ("direction", "mass_mg", "rate_K_per_min"):
        assert getattr(scene.curves[0], field) == curve[field] == row[field]
    return row


@pytest.mark.parametrize("word,template,lines", [
    ("Mg", RATE, "one"), ("MgO", RATE, "two"), ("5.28 mg", RATE, "one"),
    ("{masses} mg", RATE, "one"), ("K/min", MASS, "one"), ("10 K/min", MASS, "two"),
])
def test_numbers_in_substance_names_leave_calibration_unchanged(word, template, lines):
    scene = make_plot(config(template, word, lines), 6686)
    assert scene.mass_mg == 5.28 and scene.rate_K_per_min == 10
    check_heat(scene)


def test_base_title():
    cfg = config(extra=["mass-text", "rate-text"]).set("rate-text", place="once in a corner")
    scene = make_plot(cfg, 6686)
    assert scene.title_text == "Sample mass 5.28 mg, heating rate 10 K/min"
    check_heat(scene)


@pytest.mark.parametrize("comma", [False, True])
def test_title_number_format_does_not_change_rates(comma):
    numbers = NumberStyle(decimal_comma=comma)
    for speed in [*load().mutators["scan-rate"]["rate"], 7.5, 1.23456, 1e-5, 12.345678]:
        title = Title([5.28], [speed], ["heating"])
        expected = f"Sample mass 5.28 mg, heating rate {speed:g} K/min"
        assert title.text(numbers) == (expected.replace(".", ",") if comma else expected)
        assert title.rates == [speed]


@pytest.mark.parametrize("unit", ["W/g", "mW/mg"])
def test_normalized_units_with_two_line_title(unit):
    cfg = config(RATE, lines="two", extra=["decimal-sign", "scan-rate", "y-unit"])
    scene = make_plot(cfg.set("scan-rate", rate=7.5).set("y-unit", unit=unit), 6686)
    assert scene.title_text == "Al,\n7,5 K/min"
    check_heat(scene)


@pytest.mark.parametrize("template,key,params,group,printed", [
    (RATE, "mass-text", {"form": "{m} mg"}, "corner texts", "5.28 mg"),
    (MASS, "rate-text", {"place": "at each curve", "form": "°C/min"}, "other", "10 °C/min"),
])
def test_field_supplements_title(template, key, params, group, printed):
    scene = make_plot(config(template, lines="two", extra=[key]).set(key, **params), 6686)
    label, = scene.texts.artists(group, curve=0)
    assert label.get_text() == printed
    check_heat(scene)


def test_export_preserves_backed_fields_and_random_state():
    cfg = config("none", extra=["rate-text", "mass-text", "event-number", "text-backing", "decimal-sign",
                                "scan-rate", "specks"])
    cfg = cfg.set("rate-text", place="once in a corner", form="°C min⁻¹").set("mass-text", form="m = {m} mg")
    cfg = cfg.set("event-number", count=2).set("scan-rate", rate=7.5).set("specks", count=5, size=1)
    scene = make_plot(cfg.set("text-backing", density=0.8), 6686)
    artists = scene.texts.artists("corner texts")
    assert [a.get_text() for a in artists] == ["m = 5,28 mg", "7,5 °C min⁻¹"]

    def state():
        return (scene.png, scene.output, deepcopy({k: (r.values, r.rng.bit_generator.state)
                                                  for k, r in scene.runs.items()}),
                [(a.get_text(), a.get_alpha(), a.get_visible(), a.get_bbox_patch().get_facecolor(),
                  a.figure.dpi) for a in artists])

    before = state()
    items = rows(scene)
    curve, = labels.record(scene, "test.png")["curves"]
    assert len(items) == 2 and state() == before
    for row, event in zip(items, curve["events"], strict=True):
        assert row["dH"] == event["truth"]["dH"] is not None


def test_rounded_title_preserves_exact_rate():
    scene = make_plot(config(extra=["scan-rate"]).set("scan-rate", rate=12.345678), 6686)
    assert scene.title_text.endswith("12.3457 K/min")
    assert check_heat(scene)["rate_K_per_min"] == 12.345678


@pytest.mark.parametrize("vary", [False, True])
def test_each_curve_keeps_its_own_calibration(vary):
    extra = ["curve-count", "strips", "name-place"] + (["scan-rate"] if vary else [])
    cfg = config(extra=extra).set("curve-count", count=3).set("name-place", place="none")
    scene = make_plot(cfg.set("strips", scales="own scales").set("scan-rate", scope="per curve"), 6686)
    assert len({c.mass_mg for c in scene.curves}) > 1
    assert (len({c.rate_K_per_min for c in scene.curves}) > 1) == vary
    items = rows(scene)
    for row, curve in zip(items, scene.curves, strict=True):
        assert row["mass_mg"] == curve.mass_mg and row["rate_K_per_min"] == curve.rate_K_per_min
        assert row["dH"] == curve.drawn_events[0].truth["dH"] is not None
