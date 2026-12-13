"""Final-raster evidence, independent targets and image routing."""
import io
from copy import deepcopy

import numpy as np
import pytest
from PIL import Image, ImageDraw

from dscgen import MUTATORS, labels, load, make_plot, visibility, visibility_raster
from dscgen.visibility import available_targets
from dscgen.visibility_raster import stroke


def rows(scene):
    return labels.rows(scene, "test" + scene.image.ext, labels.columns(MUTATORS))


@pytest.mark.parametrize("seed,extra,expected,route", [
    (6686, [], (176, 0), "refusal"),
    (174, [], (116, 1), "review"),
    (6686, ["jpeg", "specks"], (1437, 0), "refusal"),
])
def test_erased_or_isolated_peak(seed, extra, expected, route):
    scene = make_plot(load().only(["dpi", "two-color", *extra]), seed)
    line = scene.curves[0]
    saved = scene.output
    state = deepcopy({k: (r.values, r.rng.bit_generator.state) for k, r in scene.runs.items()})
    row, = rows(scene)
    assert row["peak_inside_box"] and row["peak_inside_image"]
    evidence = stroke(scene, line)
    ev, = line.drawn_events
    band = np.abs(ev.profile(evidence.t)) >= ev.height / 2
    assert (len(evidence.changed_t), np.count_nonzero(evidence.hit & band)) == expected
    assert row["image_route"] == route
    assert row["peak_reason"] == ("single_column" if seed == 174 else "no_local_contribution")
    assert row["peak_C"] is not None and row["dH"] is not None and not available_targets(row)
    assert scene.output == saved and line.handle.get_visible()
    assert state == {k: (r.values, r.rng.bit_generator.state) for k, r in scene.runs.items()}


def test_uniform_refusal_and_true_empty():
    scene = make_plot(load().only(["curve-thickness", "dpi", "two-color"]), 6686)
    row, = rows(scene)
    assert row["image_route"] == "refusal" and row["peak_reason"] == "uniform_image"
    assert row["tg_state"] == "na" and not available_targets(row)
    empty = make_plot(load().only(["event-number"]).set("event-number", count=[0, 1]), 1)
    assert not rows(empty)
    assert labels.record(empty, "test.png")["image_route"] == "empty"


def test_white_peak_pixel_with_noisy_visible_trace_and_zero_target():
    scene = make_plot(load().only(["noise-level"]).set("noise-level", sigma=[.1, .1]), 174)
    row, = rows(scene)
    pixel = Image.open(io.BytesIO(scene.output)).convert("RGB").getpixel((int(row["peak_x"]), int(row["peak_y"])))
    assert pixel == (255, 255, 255)
    assert row["peak_state"] == row["peak_C_state"] == "visible"
    values = available_targets({k: str(v) for k, v in dict(row, peak_C=0.).items()})
    assert values["peak_C"] == 0. and values["peak"] == (row["peak_x"], row["peak_y"])
    assert "tg" not in values and "direction" not in values and "seed" not in values


def test_obstacle_and_unrelated_ink_on_one_of_two_peaks(monkeypatch):
    cfg = load().only(["event-number"]).set("base", event=["melting"]).set("event-number", count=[2, 2])
    scene = make_plot(cfg, 6686)
    points = labels.final_points(scene)
    first, second = [points[("peak", 0, j)] for j in (0, 1)]
    split = int((first[0] + second[0]) / 2)
    x, y = map(int, second[:2])
    render = visibility_raster._render
    calls = []

    def obstructed(root, handle, hide):
        calls.append(hide)
        img = Image.open(io.BytesIO(render(root, handle, hide)))
        draw = ImageDraw.Draw(img)
        draw.rectangle((split, 0, img.width - 1, img.height - 1), fill="white")
        draw.rectangle((x - 3, y - 3, x + 3, y + 3), fill="black")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    scene.output = scene.png = obstructed(scene, scene.curves[0].handle, False)
    calls.clear()
    monkeypatch.setattr(visibility_raster, "_render", obstructed)
    a, b = rows(scene)
    assert a["peak_use"] and a["left_use"] and a["right_use"]
    assert b["peak_state"] == "hidden" and not b["left_use"] and not b["right_use"]
    assert a["image_route"] == b["image_route"] == "numeric"
    assert labels.record(scene, "test.png")["image_route"] == "numeric"
    assert calls == [False, True]


def test_decisions_are_local_to_each_quantity_and_calibration():
    scene = make_plot(load().only(["y-numbers"]).set("base", event=["melting"]), 6686)
    line = scene.curves[0]
    ev, = line.drawn_events
    row, = rows(scene)
    assert row["peak_use"] and row["peak_C_use"] and not row["event_y_use"] and not row["dH_use"]
    assert row["dH_reason"] == "missing_tick_labels"
    ref = labels.record(scene, "test.png")["curves"][0]["events"][0]["reference"]
    ref["points"][ref["sides"]["left"]]["in_break"] = True
    masks = visibility.event_masks(scene, line, ev, ref)
    assert masks["right"]["use"] and masks["peak"]["use"] and masks["left"]["reason"] == "line_break"
    ref.update(order="undefined_tangent", sides={})
    ref["points"]["end"] = None
    masks = visibility.event_masks(scene, line, ev, ref)
    assert masks["peak"]["use"] and masks["left"]["reason"] == "undefined_tangent"


@pytest.mark.parametrize("key", ["strips", "right-scale"])
def test_shared_temperature_axis_and_y_unit(key):
    cfg = load().only(["curve-count", key]).set("curve-count", count=[2, 2])
    items = rows(make_plot(cfg, 6686))
    assert len(items) == 2 and all(r["peak_C_use"] and r["event_y_use"] for r in items)


def test_step_after_rotation_and_resize():
    cfg = load().only(["rotation", "stretch"]).set("base", event=["glass_transition"])
    row, = rows(make_plot(cfg, 6686))
    assert row["tg_use"] and row["tg_C_use"]
    assert row["peak_state"] == row["dH_state"] == "na"


def test_unreproducible_scene_goes_to_review():
    scene = make_plot(load(), 6686)
    scene.curves[0].handle.set_color("red")
    row, = rows(scene)
    assert row["image_route"] == "review" and row["peak_reason"] == "unverified_replay"


@pytest.mark.parametrize("seed,side,other,contact", [
    (14, "right", "left", 264.84),
    (9, "right", "left", 273.66),
    (30, "left", "right", 112.61),
])
def test_missing_tangent_contact_despite_visible_intercept(seed, side, other, contact):
    cfg = load().only(["line-breaks"])
    if seed != 14:
        cfg = cfg.set("base", event=["melting"])
    if seed == 30:
        cfg = cfg.set("line-breaks", number=[4, 4], length=[.06, .06])
    scene = make_plot(cfg, seed)
    row, = rows(scene)
    gaps = scene.curves[0].info["line-breaks"]["gaps_C"][0]
    assert any(a < contact < b for a, b in gaps)
    assert not row[side + "_in_break"] and not row["peak_in_break"]
    assert row[side + "_reason"] == "missing_tangent_contact"
    assert row[side + "_state"] == row[side + "_C_state"] == row["dH_state"] == "review"
    assert row[other + "_use"] and row[other + "_C_use"]
    assert row["peak_use"] and row["peak_C_use"]


def test_missing_slope_between_visible_contact_and_intercept():
    cfg = load().only(["line-breaks"]).set("line-breaks", number=[4, 4], length=[.005, .005])
    scene = make_plot(cfg, 14)
    row, = rows(scene)
    assert any(264.84 < a < b < row["right_C"] for a, b in scene.curves[0].info["line-breaks"]["gaps_C"][0])
    assert row["right_reason"] == row["dH_reason"] == "incomplete_interval"
    assert row["left_use"] and row["peak_use"]


def test_clipped_contact_with_intercept_still_in_frame():
    cfg = load().only(["cut-tip"]).set("base", event=["melting"], noise="low", convention="exo_up")
    scene = make_plot(cfg.set("cut-tip", share=[.52, .52], side="bottom"), 14)
    row, = rows(scene)
    line = scene.curves[0]
    assert np.interp(264.84, line.T, line.y) < min(line.handle.axes.get_ylim())
    assert row["right_inside_box"] and row["right_reason"] == "missing_tangent_contact"
    assert row["left_use"] and row["peak_reason"] == "outside_axes" and not row["dH_use"]


@pytest.mark.parametrize("factor", [80, 4])
def test_restored_pixels_cannot_replace_independent_source_samples(factor):
    cfg = load().only(["dpi"]).set("base", event=["melting"]).set("dpi", factor=[factor, factor], size=["restored"])
    scene = make_plot(cfg, 6686)
    assert scene.image.size == (1200, 750)
    row, = rows(scene)
    if factor == 80:
        assert row["image_route"] == "review"
        assert not available_targets(row)
        assert all(stroke(scene, scene.curves[0]).calibration[:2])
    else:
        assert len(available_targets(row)) == 8
