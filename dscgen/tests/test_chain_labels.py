"""Event exports checked against physical constructions and the encoded pixels."""
import csv
import json
import math

import numpy as np
import pytest
from PIL import Image

from dscgen import draw, generate, load, stages

from .helpers import with_test_mutators


def _export(cfg, seed, folder):
    out = generate(cfg, 1, seed, folder)
    rec = json.loads((out / "plots.jsonl").read_text(encoding="utf-8"))
    with (out / "labels.csv").open(encoding="utf-8", newline="") as f:
        return rec, list(csv.DictReader(f))


def test_cooled_gaussian_answers_in_kelvin_and_mw(tmp_path):
    cfg = (load().only(["cooling", "scan-rate", "signal-strength", "x-unit", "y-unit"])
           .set("base", event="melting", baseline="flat", convention="exo_up")
           .set("cooling", direction="cooling").set("scan-rate", rate=7.5)
           .set("signal-strength", factor=2.5).set("x-unit", unit="K").set("y-unit", unit="mW"))
    rec, (row,) = _export(cfg, 3, tmp_path)
    ev, = rec["curves"][0]["events"]
    assert ev["skew"] == 0 and row["event"] == "crystallization"
    assert (row["direction"], row["x_unit"], row["y_unit"]) == ("cooling", "K", "mW")
    assert float(row["rate_K_per_min"]) == 7.5
    center = ev["event_C"]
    sigma = ev["width_K"] / math.sqrt(8 * math.log(2))
    # Gaussian inflections are at ±sigma. Their tangents hit zero at ±2 sigma.
    # Allow one 0.01 K truth-grid step for sampling and the discrete derivative.
    for field, t in (("onset", center + 2 * sigma), ("start", center + 2 * sigma),
                     ("peak", center), ("end", center - 2 * sigma)):
        assert float(row[field + "_C"]) == pytest.approx(t, abs=0.01)
        assert ev["reference"]["points"][field]["temperature_C"] == float(row[field + "_C"])
    assert row["left_recording_role"] == "end" and row["right_recording_role"] == "start"
    # Both tails beyond this window are over 9 sigma away. Mass affects mW, never J/g.
    heat = 2.5 * ev["height"] * sigma * math.sqrt(2 * math.pi) * 60 / 7.5
    assert float(row["dH"]) == pytest.approx(heat, rel=1e-10)
    assert ev["truth"]["dH"] == float(row["dH"])
    x, y = ev["plot_points"]["peak"]
    assert x == pytest.approx(float(row["peak_C"]) + 273.15, abs=1e-10)
    # Interpolate the analytical curve at the recorded 0.1 K samples.
    grid = np.arange(-1, 2) / 10 + round(float(row["peak_C"]), 1)
    profile = ev["height"] * np.exp(-0.5 * ((grid - center) / sigma) ** 2)
    expected = 2.5 * float(row["mass_mg"]) * (ev["offset"] + np.interp(float(row["peak_C"]), grid, profile))
    assert y == float(row["event_y"]) == pytest.approx(expected, abs=1e-10)


def test_cut_recording_preserves_zero_temperature_and_empty_pixels(tmp_path, monkeypatch):
    original = stages.build_curve

    def late(scene, line):
        line.T = line.T[line.T > 1]
        original(scene, line)

    monkeypatch.setattr(stages, "build_curve", late)
    # Center the Gaussian on zero so its recorded tail still contains the end intercept.
    draw = stages.draw_events

    def centered(scene, curve):
        draw(scene, curve)
        curve.events[0].p.update(event_C=0., window_mid_C=0.)

    monkeypatch.setattr(stages, "draw_events", centered)
    cfg = load().only(["rotation"]).set("rotation", angle=12).set("base", event="melting")
    rec, (row,) = _export(cfg, 3, tmp_path)
    ref = rec["curves"][0]["events"][0]["reference"]
    assert float(row["peak_C"]) == ref["points"]["peak"]["temperature_C"] == 0
    assert row["tg_C"] == row["tg_in_recording"] == row["event_y"] == ""
    for name in ("start", "onset", "peak"):
        point = ref["points"][name]
        assert float(row[name + "_C"]) == point["temperature_C"]
        assert row[name + "_in_recording"] == "False" and point["in_recording"] is False
        assert row[name + "_hidden"] == "True" and name + "_occluded" not in row
        assert "occluded" not in point
        assert point["xy_px"] is point["plot_xy"] is None
        for suffix in ("x", "y", "inside_image", "inside_box", "covered"):
            assert row[f"{name}_{suffix}"] == ""
    assert row["end_in_recording"] == "True" and row["end_x"] and row["end_y"]
    assert row["boundary_order"] == "missing" and row["left_C"] == row["right_C"] == ""


def test_opaque_axes_without_rows_keep_every_covered_point(tmp_path, monkeypatch):
    finish = draw._finish

    def cover(scenes, fig, dpi):
        overlay = scenes[0].add_inset("opaque", (0., 0., 1., 1.))
        overlay.set(xticks=[], yticks=[], facecolor="white", zorder=100)
        return finish(scenes, fig, dpi)

    monkeypatch.setattr(draw, "_finish", cover)
    cfg = load().only(["rotation"]).set("rotation", angle=12).set("base", event="melting")
    rec, (row,) = _export(cfg, 3, tmp_path)
    assert not rec["geometry"]["axes"]["opaque"]["rows"] and row["axis"] == "main"
    assert float(row["dH"]) > 0
    for key in ("peak", "onset", "start", "end", "left", "right"):
        assert row[key + "_covered"] == "1"
        assert row[key + "_hidden"] == "True" and key + "_occluded" not in row
        assert row[key + "_x"] and row[key + "_y"] and row[key + "_C"]


def test_rotated_step_can_reverse_left_and_right_while_cooling(tmp_path):
    cfg = (load().only(["cooling", "rotation"]).set("base", event="glass_transition", style="plain",
                                                      noise="low", baseline="flat")
           .set("cooling", direction="cooling").set("rotation", angle=36))
    roles = set()
    for convention in ("exo_up", "exo_down"):
        rec, (row,) = _export(cfg.set("base", convention=convention), 3, tmp_path / convention)
        event, = rec["curves"][0]["events"]
        c, half = event["event_C"], event["width_K"] / 2
        # A tanh centered well inside the window. Allow one truth-grid step.
        for field, t in (("start", c + half), ("tg", c), ("end", c - half)):
            assert float(row[field + "_C"]) == pytest.approx(t, abs=.01)
        assert row["peak_C"] == row["onset_C"] == row["dH"] == ""
        assert float(row["left_x"]) < float(row["right_x"])
        for side in ("left", "right"):
            role = row[side + "_recording_role"]
            for suffix in ("_C", "_x", "_y"):
                assert row[side + suffix] == row[role + suffix]
        roles.add(row["left_recording_role"])
    assert roles == {"start", "end"}


def _check_marker(rows, rgb):
    assert len(rows) == 1, "one drawn event must have one row"
    row, = rows
    # The probe draws one magenta ellipse. Its centroid uses pixel centers, not pixel edges.
    red, green, blue = rgb.astype(float).transpose(2, 0, 1)
    ink = np.maximum(0, np.minimum(red, blue) - green)
    assert ink.sum() > 0
    for axis, weights in (("x", ink.sum(axis=0)), ("y", ink.sum(axis=1))):
        center = np.average(np.arange(weights.size) + .5, weights=weights)
        # Allow half a pixel for antialiasing and resampling.
        assert abs(float(row["peak_" + axis]) - center) < .5, f"peak_{axis} differs from marker centroid"


def test_exported_point_follows_raster_through_crop_rotation_stretch_and_resize(tmp_path):
    with with_test_mutators() as cfg:
        cfg = (cfg.only(["test-probe", "page-margins", "rotation", "stretch", "dpi"])
               .set("base", event="melting", style="printout")
               .set("page-margins", margin=-.02).set("rotation", angle=23)
               .set("stretch", factor=1.27).set("dpi", size="small", factor=1.8))
        rec, rows = _export(cfg, 3, tmp_path)
    with Image.open(tmp_path / rec["path"]) as im:
        _check_marker(rows, np.asarray(im.convert("RGB")))
    point = rec["curves"][0]["events"][0]["reference"]["points"]["peak"]
    assert point["xy_px"] == [float(rows[0][f"peak_{axis}"]) for axis in ("x", "y")]
