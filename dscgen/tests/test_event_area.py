"""Full area of one peak in the final raster, including the part outside a crop."""
import csv
import json
import math

import pytest

from dscgen import generate, load, make_plot

from .helpers_labels import label_rows

AREAS = ("area_px2", "area_frac", "area_axes_frac")


def check_area(row, plot_area):
    """Compare with the polygon area of the four final corners (shoelace formula)."""
    corners = [(float(row[f"box_{c}_x"]), float(row[f"box_{c}_y"])) for c in ("tl", "tr", "br", "bl")]
    box = abs(sum(x * v - y * u for (x, y), (u, v) in zip(corners, corners[1:] + corners[:1]))) / 2
    dx = float(row["xlim1"]) - float(row["xlim0"])
    dy = float(row["ylim1"]) - float(row["ylim0"])
    axes_frac = plot_area / abs(dx * dy)
    pixels = axes_frac * box
    frame = int(row["img_W"]) * int(row["img_H"])
    assert pixels > 0
    # Allow roundoff from integration, coordinate transforms and the sum of corner products.
    assert tuple(float(row[k]) for k in AREAS) == pytest.approx((pixels, pixels / frame, axes_frac), rel=1e-11)


def test_full_gaussian_area_survives_cut_tip_and_crop_without_reading_enthalpy():
    cfg = (load().only(["cut-tip", "page-margins"])
           .set("base", event="melting", units="K_Wg", convention="exo_up", baseline="flat", noise="low")
           .set("cut-tip", side="bottom", share=0.65).set("page-margins", margin=-0.45))
    scene = make_plot(cfg, 3)
    event, = scene.curves[0].drawn_events
    assert event.p["skew"] == 0
    # Both edges of the truth grid are more than ten standard deviations from the peak.
    sigma = event.p["width_K"] / math.sqrt(8 * math.log(2))
    assert min(abs(t - event.center) for t in scene.curves[0].fine[[0, -1]]) > 10 * sigma
    event.truth["dH"] = 0.0  # An independent geometric label must not invert the reported enthalpy.
    row, = label_rows(scene)
    assert not row["peak_inside_box"] and not row["peak_inside_image"]
    check_area(row, event.height * sigma * math.sqrt(2 * math.pi))
    assert row["area_frac"] > 1  # The full peak can be larger than the remaining crop.


@pytest.mark.parametrize("unit", ["mW", "µV/mg"])
def test_individual_peak_areas_use_each_curves_scale_on_the_transformed_image(unit):
    cfg = (load().only(["curve-count", "event-number", "right-scale", "y-sign", "y-unit", "scan-rate",
                        "signal-strength", "rotation", "stretch"])
           .set("base", event="crystallization", units="K_Wg")
           .set("curve-count", count=2).set("event-number", count=2)
           .set("y-unit", unit=unit, factor=2.75).set("scan-rate", rate=25)
           .set("signal-strength", factor=3).set("rotation", angle=17).set("stretch", factor=1.35))
    rows = label_rows(make_plot(cfg, 3))
    assert len(rows) == 4 and {r["axis"] for r in rows} == {"main", "right"}
    assert len({r["mass_mg"] for r in rows}) == 2
    for r in rows:
        assert r["y_unit"] == unit and r["ylim0"] > r["ylim1"]
        scale = r["mass_mg"] if unit == "mW" else 2.75
        check_area(r, r["dH"] * (25 / 60) * scale)


@pytest.mark.parametrize("event", ["melting", "glass_transition"])
def test_csv_and_json_agree_for_each_panel_and_branch(tmp_path, event):
    cfg = (load().only(["panels", "return-loop", "signal-strength", "rotation"])
           .set("base", event=event, units="K_Wg").set("panels", rows=1, cols=2)
           .set("signal-strength", factor=2.5).set("rotation", angle=6))
    out = generate(cfg, 1, 3, tmp_path / "set")
    rec = json.loads((out / "plots.jsonl").read_text(encoding="utf-8"))
    panels = [rec, *rec["panels"]]
    with (out / "labels.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4 and {(r["panel"], r["branch"]) for r in rows} == {
        ("0", "0"), ("0", "1"), ("1", "0"), ("1", "1")}
    for r in rows:
        curve, = panels[int(r["panel"])]["curves"]
        line = [curve, *curve["branches"]][int(r["branch"])]
        saved, = line["events"]
        ref = saved["reference"]
        if event == "glass_transition":
            assert all(r[k] == "" and ref[k] is None for k in AREAS)
        else:
            assert all(float(r[k]) == ref[k] for k in AREAS)
            check_area(r, saved["truth"]["dH"] * line["rate_K_per_min"] / 60)
