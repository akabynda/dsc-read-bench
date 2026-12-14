"""Only printed values and units can supply heat calibration."""
import numpy as np
import pytest
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox

from dscgen import load, make_plot, visibility, visibility_raster
from dscgen.mutators.font_family import missing
from dscgen.readability import _Mark
from dscgen.tests.test_heat_calibration import RATE, check_heat, config, rows


def scan_config(extra=()):
    cfg = load().only(["scan-rate", "curve-colors", "curve-thickness", "plot-title-visible",
                       "font-size", "dpi", "two-color", *extra])
    cfg = cfg.set("base", event="melting", units="K_Wg", noise="low", baseline="flat", style="plain")
    cfg = cfg.set("scan-rate", rate=1).set("curve-colors", palette="one black").set("curve-thickness", width=3)
    return cfg.set("plot-title-visible", template=RATE, lines="two").set("dpi", size="small", factor=1.75)


@pytest.mark.parametrize("share,reason", [(.33, "unverified_scan_rate"), (.84, None)])
def test_two_line_rate_after_scanning(share, reason):
    scene = make_plot(scan_config().set("two-color", share=share), 182)
    assert scene.title_text == "glucose,\n1 K/min"
    check_heat(scene, reason)


def test_same_image_cannot_supply_two_different_heats():
    cfg = scan_config(["signal-strength", "noise-level", "y-offset", "axis-thickness"])
    cfg = cfg.set("noise-level", sigma=.005).set("axis-thickness", width=1.6).set("two-color", share=.33)
    first = make_plot(cfg.set("signal-strength", factor=1).set("y-offset", offset=1.25), 182)
    # Doubling the rate and halving the signal keeps this flat peak fixed.
    # Compensate for the halved baseline using the actual signed offset scale.
    offset = first.runs["y-offset"].values
    shift = first.curves[0].events[0].p["offset"] / (2 * offset["range"][0] * offset["sign"][0])
    cfg = cfg.set("scan-rate", rate=2).set("signal-strength", factor=.5).set("y-offset", offset=1.25 + shift)
    second = make_plot(cfg, 182)
    assert first.png != second.png and first.output == second.output
    for scene in (first, second):
        check_heat(scene, "unverified_scan_rate")
    a, b = rows(first)[0], rows(second)[0]
    assert a["dH"] != b["dH"]
    targets = visibility.available_targets(a)
    assert targets == visibility.available_targets(b)
    assert set(targets) == {"left", "right", "peak", "left_C", "right_C", "peak_C", "event_y"}


def test_one_missing_digit_in_two_digit_rate():
    cfg = load().only(["plot-title-visible", "font-size", "dpi", "two-color"])
    cfg = cfg.set("base", event="melting", units="K_Wg", noise="low", baseline="flat", style="printout")
    cfg = cfg.set("plot-title-visible", template=RATE, lines="two").set("dpi", size="small", factor=1.75)
    scene = make_plot(cfg.set("two-color", share=.33), 182)
    assert scene.title_text == "glucose,\n10 K/min"
    row, = rows(scene)
    assert row["peak_use"] and row["dH"] is not None and not row["dH_use"]


@pytest.mark.parametrize("key,factor,share,printed", [
    ("mass-text", 2.5, .576, False),  # the decimal point and the next digit disappear
    ("mass-text", 2.5, .84, False),   # only the point disappears
    ("mass-text", 1.55, .84, True),
    ("rate-text", 1.55, .347, False),  # the leading 2 disappears
    ("rate-text", 1.55, .84, True),
])
def test_corner_value_before_jpeg(key, factor, share, printed):
    cfg = load().only(["scan-rate", "curve-colors", "curve-thickness", "plot-title-visible", key,
                       "font-family", "font-size", "dpi", "two-color", "jpeg"])
    mass = key == "mass-text"
    cfg = cfg.set("base", event="melting", units="C_mW" if mass else "K_Wg",
                  noise="low", baseline="flat", style="plain")
    cfg = cfg.set("scan-rate", rate=20).set("curve-colors", palette="one black").set("curve-thickness", width=3)
    cfg = cfg.set("font-family", family="Times New Roman").set("dpi", size="small", factor=factor)
    if mass:
        cfg = cfg.set("plot-title-visible", template=RATE, lines="one").set(key, form="{m} mg")
    else:
        cfg = cfg.set("plot-title-visible", template="none").set(key, place="once in a corner", form="K/min")
    scene = make_plot(cfg.set("two-color", share=share).set("jpeg", quality=80), 5)
    label, = scene.texts.artists("corner texts")
    assert label.get_text() == ("12.29 mg" if mass else "20 K/min")
    # Axis units can also lose letters. Check the extra label independently.
    assert visibility_raster.printed(scene, label) == printed
    row, = rows(scene)
    assert row["peak_use"] and row["dH"] is not None and row["dH_use"] == printed


@pytest.mark.skipif(bool(missing(["Times New Roman"])), reason="requires the Times New Roman K/slash overlap")
@pytest.mark.parametrize("jpeg,level,reason", [
    (False, 167.2494, "unverified_scan_rate"),
    (True, 167.2494, "unverified_scan_rate"),
    (True, 166.5, None),
    (True, 168.5, None),
])
def test_rate_separator_sharing_ink_with_k(jpeg, level, reason):
    # One pixel changes when the slash is hidden at each adjacent level, none at 167.
    keys = ["curve-colors", "plot-title-visible", "mass-text", "rate-text", "font-family", "font-size",
            "dpi", "two-color"]
    if jpeg:
        keys.extend(["jpeg", "scan-rate", "curve-thickness"])
    cfg = load().only(keys).set("base", event="melting", units="C_mW", noise="low", baseline="flat", style="plain")
    cfg = cfg.set("curve-colors", palette="one black").set("plot-title-visible", template="none")
    cfg = cfg.set("mass-text", form="Sample mass: {m} mg").set("rate-text", place="once in a corner", form="K/min")
    cfg = cfg.set("font-family", family="Times New Roman").set("dpi", size="small", factor=1.55)
    if jpeg:
        cfg = cfg.set("scan-rate", rate=20).set("curve-thickness", width=3).set("jpeg", quality=80)
    scene = make_plot(cfg.set("two-color", share=level / 255), 5)
    assert visibility_raster.printed(scene, scene.texts.rate_labels[None]) == (reason is None)
    check_heat(scene, reason)


def cover(scene, artist, part, rule=False):
    """Cover part of the text in the source figure without changing the layout."""
    fig = artist.figure
    dpi = fig.dpi
    try:
        fig.set_dpi(scene.spec.dpi)
        renderer = RendererAgg(1, 1, scene.spec.dpi)
        box = artist.get_window_extent(renderer)
        text = artist.get_text()
        i = text.index(part)
        prop = artist.get_fontproperties()
        left = box.x0 + renderer.get_text_width_height_descent(text[:i], prop, False)[0]
        right = box.x0 + renderer.get_text_width_height_descent(text[:i + len(part)], prop, False)[0]
        window = Bbox.from_extents(left - 2, box.y0 - 2, right + 2, box.y1 + 2)
        frame = fig.transFigure.inverted().transform_bbox(window)
    finally:
        fig.set_dpi(dpi)
    plate = Rectangle((frame.x0, frame.y0), frame.width, frame.height, transform=fig.transFigure,
                      facecolor="white", edgecolor="none", alpha=1 if rule else .75, zorder=995)
    plate.set_in_layout(False)
    fig.add_artist(plate)
    if rule:
        y = (frame.y0 + frame.y1) / 2
        fig.add_artist(Line2D([frame.x0, frame.x1], [y, y], transform=fig.transFigure, color="black", zorder=999))
    scene.png = visibility_raster._render(scene, artist, hide=False)
    scene.output = visibility_raster._replay(scene, scene.png)


def test_foreign_line_instead_of_title():
    scene = make_plot(config(), 6686)
    title = scene.curves[0].handle.axes.title
    cover(scene, title, title.get_text(), rule=True)
    check_heat(scene, "unverified_scan_rate")


@pytest.mark.parametrize("form,part,reason", [
    ("m = {m} mg", "m =", None),
    ("Sample mass: {m} mg", "Sample mass:", None),
    ("m = {m} mg", "5.28", "unverified_mass"),
    ("Sample mass: {m} mg", "mg", "unverified_mass"),
])
def test_corner_mass_needs_its_value_and_unit(form, part, reason):
    cfg = config(RATE, "MgO", extra=["mass-text", "curve-colors", "curve-thickness", "two-color"])
    cfg = cfg.set("mass-text", form=form).set("curve-colors", palette="one black").set("curve-thickness", width=3)
    scene = make_plot(cfg.set("two-color", share=.58), 6686)
    cover(scene, scene.texts.mass_label, part)
    check_heat(scene, reason)


@pytest.mark.parametrize("template,part", [(RATE, "paraffin wax"), (None, "5.28")])
def test_normalized_rate_survives_loss_of_optional_text(template, part):
    cfg = config(template, "paraffin wax", extra=["y-unit", "curve-colors", "curve-thickness", "two-color"])
    cfg = cfg.set("y-unit", unit="W/g").set("curve-colors", palette="one black").set("curve-thickness", width=3)
    scene = make_plot(cfg.set("two-color", share=.58), 6686)
    cover(scene, scene.curves[0].handle.axes.title, part)
    check_heat(scene)


def test_ligature_and_empty_line_do_not_move_rate(monkeypatch):
    fig = Figure(figsize=(7, 2), dpi=150)
    renderer = RendererAgg(1, 1, fig.dpi)
    artist = fig.text(.5, .5, "paraffin wax, 10 K/min", fontfamily="DejaVu Sans")
    artist.set_fontfeatures(["liga=1"])

    def missing():
        mark = _Mark(0, "", artist, artist.get_window_extent(renderer))
        return visibility_raster._lost_letters(artist, mark.bounds, np.ones(mark.masks[0].shape, bool))

    assert all(i < artist.get_text().index("10") for i in missing())
    artist.set_text("top\n\n10 K/min")
    artist.set_fontfeatures(None)
    assert not missing()
    monkeypatch.setattr(RendererAgg, "draw_text", lambda *args, **kwargs: None)
    assert missing() == tuple(i for i, char in enumerate(artist.get_text()) if not char.isspace())
