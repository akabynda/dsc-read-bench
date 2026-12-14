"""Scanned figures retain their original calibration even when two outputs are identical."""
import pytest

from dscgen import load, make_plot

from .test_heat_calibration import RATE, check_heat


def scan_config(extra=()):
    cfg = load().only(["scan-rate", "curve-colors", "curve-thickness", "plot-title-visible",
                       "font-size", "dpi", "two-color", *extra])
    cfg = cfg.set("base", event="melting", units="K_Wg", noise="low", baseline="flat", style="plain")
    cfg = cfg.set("scan-rate", rate=1).set("curve-colors", palette="one black").set("curve-thickness", width=3)
    return cfg.set("plot-title-visible", template=RATE, lines="two").set("dpi", size="small", factor=1.75)


@pytest.mark.parametrize("share", [.33, .84])
def test_two_line_rate_after_scanning(share):
    scene = make_plot(scan_config().set("two-color", share=share), 182)
    assert scene.title_text == "glucose,\n1 K/min"
    check_heat(scene)


def test_same_image_with_two_different_heats_keeps_both_values():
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
    a, b = check_heat(first), check_heat(second)
    assert a["dH"] != b["dH"]
    for field in ("left", "right", "peak"):
        for suffix in ("x", "y", "C"):
            assert a[f"{field}_{suffix}"] == b[f"{field}_{suffix}"]
    assert a["event_y"] == b["event_y"]


def test_scanned_two_digit_rate():
    cfg = load().only(["plot-title-visible", "font-size", "dpi", "two-color"])
    cfg = cfg.set("base", event="melting", units="K_Wg", noise="low", baseline="flat", style="printout")
    cfg = cfg.set("plot-title-visible", template=RATE, lines="two").set("dpi", size="small", factor=1.75)
    scene = make_plot(cfg.set("two-color", share=.33), 182)
    assert scene.title_text == "glucose,\n10 K/min"
    assert check_heat(scene)["rate_K_per_min"] == 10


@pytest.mark.parametrize("key,factor", [("mass-text", 2.5), ("rate-text", 1.55)])
def test_corner_value_before_jpeg(key, factor):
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
    scene = make_plot(cfg.set("two-color", share=.84).set("jpeg", quality=80), 5)
    label, = scene.texts.artists("corner texts")
    assert label.get_text() == ("12.29 mg" if mass else "20 K/min")
    check_heat(scene)
