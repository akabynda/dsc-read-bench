"""Heat-flow calibration must be recoverable from the rendered parameter fields."""
import io
from copy import deepcopy
from types import SimpleNamespace

import pytest
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.text import Text
from PIL import Image, ImageDraw

from dscgen import MUTATORS, labels, load, make_plot, visibility, visibility_raster
from dscgen.draw import Title
from dscgen.generate import target_record
from dscgen.numbers import NumberStyle
from dscgen.scene import Units
from dscgen.visibility import available_targets

MASS = "{substance}, {mass} mg"
RATE = "{substance}, {rate} K/min"


def config(template=None, word="Al", lines="one", extra=()):
    keys = [*extra] if template is None else ["plot-title-visible", *extra]
    cfg = load().only(keys).set("base", event="melting", units="C_mW", noise="low", style="plain")
    if template is not None:
        cfg = cfg.set("plot-title-visible", template=template, lines=lines)
    return cfg.update({"words": {"substances": [word]}})


def rows(scene):
    return labels.rows(scene, "test.png", labels.columns(MUTATORS))


def check_heat(scene, reason=None):
    row, = rows(scene)
    curve = labels.record(scene, "test.png")["curves"][0]
    event = curve["events"][0]
    assert event["truth"]["dH"] == row["dH"] is not None
    assert curve["direction"] == row["direction"]
    assert row["peak_use"] and row["peak_C_use"] and row["event_y_use"]
    target = target_record("test.png", [row])["panels"][0]["curves"][0]["branches"][0]["events"][0]
    assert target == available_targets(row)
    assert not {"direction", "mass_mg", "rate_K_per_min"}.intersection(target)
    if reason is None:
        assert row["dH_use"] and target["dH"] == row["dH"]
    else:
        assert row["dH_state"] == "review" and row["dH_reason"] == reason
        assert not row["dH_use"] and "dH" not in target


@pytest.mark.parametrize("word,template,lines", [
    ("Mg", RATE, "one"), ("MgO", RATE, "two"), ("5.28 mg", RATE, "one"),
    ("{masses} mg", RATE, "one"), ("K/min", MASS, "one"), ("10 K/min", MASS, "two"),
])
def test_substance_is_never_calibration(word, template, lines):
    scene = make_plot(config(template, word, lines), 6686)
    assert scene.mass_mg == 5.28 and scene.rate_K_per_min == 10
    check_heat(scene, "unverified_mass" if template == RATE else "unverified_scan_rate")


def test_base_title_is_sufficient(monkeypatch):
    cfg = config(extra=["mass-text", "rate-text"]).set("rate-text", place="once in a corner")
    scene = make_plot(cfg, 6686)
    assert scene.title_text == "Sample mass 5.28 mg, heating rate 10 K/min"
    render = visibility_raster._render

    def only_lines(root, handle, hide):
        assert not isinstance(handle, Text)
        return render(root, handle, hide)

    monkeypatch.setattr(visibility_raster, "_render", only_lines)
    check_heat(scene)


@pytest.mark.parametrize("comma", [False, True])
def test_title_requires_exact_printed_fields(comma):
    numbers = NumberStyle(decimal_comma=comma)
    for speed in [*load().mutators["scan-rate"]["rate"], 7.5, 1.23456, 1e-5, 12.345678]:
        line = SimpleNamespace(index=0, rate_K_per_min=speed, mass_mg=5.28)
        title = Title([line.mass_mg], [speed], ["heating"])
        spec = SimpleNamespace(title=title, numbers=numbers)
        scene = SimpleNamespace(curves=[line], units=Units(), spec=spec, texts=SimpleNamespace())
        shown = title.text(numbers).replace(", heating", ",\nheating")
        expected = "unverified_scan_rate" if speed == 12.345678 else ""
        assert visibility._heat_calibration(scene, line, shown) == expected
        assert visibility._heat_calibration(scene, line, "") == "unverified_scan_rate"
        assert visibility._heat_calibration(scene, line, shown.replace(" mg", " g")) == "unverified_scan_rate"
        title.override = shown
        assert visibility._heat_calibration(scene, line, shown) == "unverified_scan_rate"


@pytest.mark.parametrize("unit", ["W/g", "mW/mg"])
def test_normalized_units_need_no_mass(unit):
    cfg = config(RATE, lines="two", extra=["decimal-sign", "scan-rate", "y-unit"])
    scene = make_plot(cfg.set("scan-rate", rate=7.5).set("y-unit", unit=unit), 6686)
    assert scene.title_text == "Al,\n7,5 K/min"
    check_heat(scene)


@pytest.mark.parametrize("template,key,params,group,printed", [
    (RATE, "mass-text", {"form": "{m} mg"}, "corner texts", "5.28 mg"),
    (MASS, "rate-text", {"place": "at each curve", "form": "°C/min"}, "other", "10 °C/min"),
])
def test_field_supplements_title(template, key, params, group, printed, monkeypatch):
    scene = make_plot(config(template, lines="two", extra=[key]).set(key, **params), 6686)
    label, = scene.texts.artists(group, curve=0)
    assert label.get_text() == printed
    check_heat(scene)
    # Even another valid form must agree with the one selected for this artist.
    other, issue = (("m = 5.28 mg", "unverified_mass") if key == "mass-text"
                    else ("10 K/min", "unverified_scan_rate"))
    monkeypatch.setattr(label, "get_text", lambda: other)
    assert visibility._heat_calibration(scene, scene.curves[0], scene.title_text) == issue


def test_backed_fields_survive_scan_once_per_artist(monkeypatch):
    cfg = config("none", extra=["rate-text", "mass-text", "event-number", "text-backing", "decimal-sign",
                                "scan-rate", "specks"])
    cfg = cfg.set("rate-text", place="once in a corner", form="°C min⁻¹").set("mass-text", form="m = {m} mg")
    cfg = cfg.set("event-number", count=2).set("scan-rate", rate=7.5).set("specks", count=5, size=1)
    scene = make_plot(cfg.set("text-backing", density=0.8), 6686)
    artists = scene.texts.artists("corner texts")
    assert [a.get_text() for a in artists] == ["m = 5,28 mg", "7,5 °C min⁻¹"]
    render, hidden = visibility_raster._render, []

    def state():
        return (scene.png, scene.output, deepcopy({k: (r.values, r.rng.bit_generator.state)
                                                  for k, r in scene.runs.items()}),
                [(a.get_text(), a.get_alpha(), a.get_visible(), a.get_bbox_patch().get_facecolor(),
                  a.figure.dpi) for a in artists])

    def watch(root, handle, hide):
        if handle in artists:
            assert handle.get_alpha() == 0 and handle.get_visible() and handle.get_bbox_patch().get_visible()
            hidden.append(handle)
        return render(root, handle, hide)

    monkeypatch.setattr(visibility_raster, "_render", watch)
    before = state()
    first, second = rows(scene)
    assert first["dH_reason"] == "incomplete_peak" and not first["dH_use"]
    assert second["dH_use"]
    line, = scene.curves
    event = labels.record(scene, "test.png")["curves"][0]["events"][1]
    masks = visibility.event_masks(scene, line, line.drawn_events[1], event["reference"])
    assert masks["dH"] == event["masks"]["dH"]
    assert len(hidden) == len(set(hidden)) == 2 and state() == before

    def failed(root, handle, hide):
        assert handle.get_alpha() == 0
        raise RuntimeError("interrupted render")

    monkeypatch.setattr(visibility_raster, "_render", failed)
    with pytest.raises(RuntimeError, match="interrupted render"):
        visibility_raster._printed(scene, artists[0])
    assert state() == before


@pytest.mark.parametrize("key,word,template,reason", [
    ("mass-text", "5.28 mg", RATE, "unverified_mass"),
    ("rate-text", "10 K/min", MASS, "unverified_scan_rate"),
])
def test_scan_obscures_only_the_real_field(monkeypatch, key, word, template, reason):
    cfg = config(template, word, extra=[key]).set("rate-text", place="once in a corner", form="K/min")
    scene = make_plot(cfg.set("mass-text", form="{m} mg"), 6686)
    artist, = scene.texts.artists("corner texts")
    assert artist.get_text() == word
    fig, dpi = artist.figure, artist.figure.dpi
    try:
        fig.set_dpi(scene.spec.dpi)
        box = artist.get_window_extent(RendererAgg(1, 1, scene.spec.dpi))
        x0, y0, x1, y1 = map(int, box.extents)
    finally:
        fig.set_dpi(dpi)
    replay = visibility_raster._replay
    present, checks = visibility_raster._text_present, []

    def checked(a, *args):
        seen = present(a, *args)
        if a is artist:
            checks.append(bool(seen))
        return seen

    def obscured(root, png):
        # A foreign stroke inside the box still leaves contrast after the calibration is erased.
        im = Image.open(io.BytesIO(replay(root, png)))
        draw = ImageDraw.Draw(im)
        y = im.height - (y0 + y1) // 2
        draw.rectangle((x0 - 4, im.height - y1 - 4, x1 + 4, im.height - y0 + 4), fill="white")
        draw.line((x0, y, x1, y), fill="black")
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()

    scene.output = obscured(scene, scene.png)
    monkeypatch.setattr(visibility_raster, "_replay", obscured)
    monkeypatch.setattr(visibility_raster, "_text_present", checked)
    check_heat(scene, reason)
    assert checks == [True, False]


def test_rounded_rate_cannot_supply_exact_heat():
    scene = make_plot(config(extra=["scan-rate"]).set("scan-rate", rate=12.345678), 6686)
    assert scene.title_text.endswith("12.3457 K/min")
    check_heat(scene, "unverified_scan_rate")


@pytest.mark.parametrize("vary,reason", [(False, "ambiguous_mass"), (True, "ambiguous_scan_rate")])
def test_unequal_parameters_still_need_review(vary, reason):
    extra = ["curve-count", "strips", "name-place"] + (["scan-rate"] if vary else [])
    cfg = config(extra=extra).set("curve-count", count=3).set("name-place", place="none")
    scene = make_plot(cfg.set("strips", scales="own scales").set("scan-rate", scope="per curve"), 6686)
    assert len({c.mass_mg for c in scene.curves}) > 1
    assert (len({c.rate_K_per_min for c in scene.curves}) > 1) == vary
    items = rows(scene)
    assert any(r["dH_reason"] == reason for r in items)
    assert all(r["dH"] is not None and "dH" not in available_targets(r) for r in items)
