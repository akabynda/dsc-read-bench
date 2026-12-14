"""Extrapolated boundaries in recording order, final raster order and exported labels."""
import csv
import hashlib
import json
import math

import numpy as np
import pytest

from dscgen import MUTATORS, generate, load, make_plot
from dscgen.boundaries import SIDES, event_reference, plot_points, screen_order, temperatures
from dscgen.labels import CORNERS, columns, covered_points, final_points, record, rows

from .helpers import with_test_mutators


@pytest.mark.parametrize("event", ["melting", "glass_transition"])
@pytest.mark.parametrize("invert", [False, True])
def test_tangents_and_inverse_projection_on_each_branch(event, invert):
    with with_test_mutators() as cfg:
        keys = ["cooling", "return-loop", "rotation"] + (["test-invert-x", "y-sign"] if invert else [])
        angle = 5 if invert else 0
        cfg = (cfg.only(keys).set("base", event=[event]).set("rotation", angle=[angle, angle])
               .set("cooling", direction=["cooling" if invert else "heating"]))
        s = make_plot(cfg, 3)
        csv_rows = rows(s, "x.png", columns(MUTATORS))
        rec = record(s, "x.png")
    pts = final_points(s)
    tl, tr, _, bl = (np.array(pts[(k,)][:2]) for k in CORNERS)
    limits = np.array([s.geometry["xlim"], s.geometry["ylim"]])
    curve, = rec["curves"]
    for r, line, saved in zip(csv_rows, s.curves[0].lines, [curve, *curve["branches"]], strict=True):
        ev, = line.drawn_events
        saved_ev, = saved["events"]
        ref = saved_ev["reference"]
        assert saved_ev["truth"] == ev.truth
        assert (r["direction"], r["event_direction"], r["event_sign"]) == (line.direction, ev.direction, ev.sign)
        assert ref["order"] == r["boundary_order"] == "ordered"
        assert r["left_x"] < r["right_x"]
        assert (r["left_recording_role"] == "start") == (line.branch == 0)
        points = ref["points"]
        if ev.is_step:
            assert points["peak"] is points["onset"] is None
            expected = ev.truth["tg_C"] + np.array([-1, 1]) * ev.p["width_K"] / 2
            np.testing.assert_allclose(sorted(ev.boundary_C.values()), expected, rtol=0, atol=0.02)
        else:
            assert points["start"] == points["onset"]
            assert points["tg"] is None
        # Independently reconstruct the baseline and check both intersections after inverse mapping.
        for side in SIDES:
            role = ref["sides"][side]
            p = points[role]
            t = p["temperature_C"]
            assert t == r[role + "_C"] == r[side + "_C"] == temperatures(line, ev)[role]
            assert p["xy_px"] == [r[side + "_x"], r[side + "_y"]] == [r[role + "_x"], r[role + "_y"]]
            level = 0.
            if ev.is_step:
                cold = (role == "start") == (line.direction == "heating")
                level = ev.profile(line.fine)[0 if cold else -1]
            expected_y = np.interp(t, line.T, line.y_map(line.baseline_at(line.T) + level))
            frac = np.linalg.solve(np.column_stack((tr - tl, tl - bl)), p["xy_px"] - bl)
            restored = limits[:, 0] + frac * (limits[:, 1] - limits[:, 0])
            np.testing.assert_allclose(restored, [s.units.x(t), expected_y], rtol=0, atol=1e-9)


def test_order_requires_independent_columns_and_finite_values():
    a, b = (-2., 4.), (0., 0.)
    assert screen_order(a, b) == ("ordered", {"left": "start", "right": "end"})
    assert screen_order(b, a) == ("ordered", {"left": "end", "right": "start"})
    for p, status in [(None, "missing"), ((math.nan, 0), "missing"), ((1., None), "missing"),
                      ((0., 2.), "equal_x"), ((0.8, 2.), "same_column")]:
        assert screen_order(b, p) == screen_order(p, b) == (status, {})


@pytest.mark.parametrize("angle,invert", [(0, False), (0, True), (5, True)])
def test_outside_recording_has_no_edge_substitute(angle, invert):
    with with_test_mutators() as cfg:
        keys = ["rotation", "test-invert-x"] if invert else ["rotation"]
        s = make_plot(cfg.only(keys).set("rotation", angle=[angle, angle]).set("base", event=["melting"]), 3)
    line = s.curves[0]
    ev, = line.drawn_events
    kept = line.T > ev.truth["onset_C"]
    line.T, line.clean = line.T[kept], line.clean[kept]
    ev.plot_points = plot_points(s.units, line, ev, recording=True)
    pts = {k: v for k, v in final_points(s).items() if k[0] not in ("start", "onset")}
    ref = event_reference(s, line, ev, 0, pts, {})
    assert ref["points"]["start"] == ref["points"]["onset"]
    assert ref["points"]["start"]["temperature_C"] == ev.truth["onset_C"]
    assert not ref["points"]["start"]["in_recording"]
    assert ref["points"]["start"]["xy_px"] is ref["points"]["start"]["plot_xy"] is None
    assert ref["points"]["end"]["xy_px"] == pts["end", 0, 0][:2]
    sides = {"left": "end", "right": "start"} if invert else {"left": "start", "right": "end"}
    assert ref["sides"] == ({} if angle else sides)


def test_no_opposite_tangent_does_not_destroy_a_known_peak_and_onset():
    s = make_plot(load().set("base", event=["melting"]), 3)
    line = s.curves[0]
    ev, = line.drawn_events
    before = ev.truth.copy()
    # An extreme profile reaches a plateau and never returns within the window.
    original = ev.profile
    ev.profile = lambda t: original(np.minimum(t, before["peak_C"]))
    ev.plot_points = plot_points(s.units, line, ev, recording=True)
    ref = event_reference(s, line, ev, 0, final_points(s), covered_points(s))
    assert ev.truth == before and ref["points"]["peak"]["temperature_C"] == before["peak_C"]
    assert ref["points"]["start"]["temperature_C"] == before["onset_C"]
    assert ref["points"]["end"] is None and not ref["sides"]
    assert ref["issues"] == {"end": "undefined_tangent"}
    row, = rows(s, "x.png", columns(MUTATORS))
    assert row["start_C"] == before["onset_C"] and row["end_C"] is row["end_x"] is row["end_y"] is None
    assert row["start_x"] is not None and row["peak_C"] == before["peak_C"]
    assert row["left_C"] is row["right_C"] is None


@pytest.mark.parametrize("x,order", [(0., "equal_x"), (.75, "same_column")])
def test_unordered_boundaries_preserve_recording_coordinates_and_zeroes(x, order):
    scene = make_plot(load().set("base", event="melting"), 3)
    # Exercise exact zeroes at the export boundary, independently of the random draws.
    event, = scene.curves[0].drawn_events
    event.truth.update(peak_C=0., dH=0.)
    event.plot_points["peak"] = (scene.units.x(0.), 0.)
    for role, pt in (("start", (0., 0.)), ("end", (x, 1.))):
        scene.image.xy[scene.points["names"].index((role, 0, 0))] = pt
    row, = rows(scene, "x.png", columns(MUTATORS))
    saved, = record(scene, "x.png")["curves"][0]["events"]
    ref = saved["reference"]
    assert ref["order"] == row["boundary_order"] == order and not ref["sides"]
    assert row["left_C"] is row["right_C"] is row["left_x"] is row["right_x"] is None
    assert row["peak_C"] == row["event_y"] == row["dH"] == saved["truth"]["dH"] == 0.
    assert row["tg_C"] is row["tg_x"] is None
    for role, xy in (("start", [0., 0.]), ("end", [x, 1.])):
        assert row[role + "_C"] == event.boundary_C[role] is not None
        assert [row[role + "_x"], row[role + "_y"]] == ref["points"][role]["xy_px"] == xy
        assert row[role + "_inside_image"] and not row[role + "_inside_box"]


def test_covered_and_cropped_boundaries_keep_their_coordinates_and_roles():
    with with_test_mutators() as cfg:
        s = make_plot(cfg.only(["test-cover", "test-rotate"]).set("base", event=["melting"]), 3)
    names = s.points["names"]
    # Move the actual cover to the first intersection in the final raster.
    start = s.image.xy[names.index(("start", 0, 0))]
    shift = start - s.image.xy[names.index(("peak", 0, 0))]
    for i, key in enumerate(names):
        if key[0].startswith("cover_"):
            s.image.xy[i] += shift
    assert covered_points(s)["start", 0, 0] and not covered_points(s)["end", 0, 0]
    s.image.crop((int(start[0]) + 1, 0, *s.image.size))
    line = s.curves[0]
    ref = event_reference(s, line, line.events[0], 0, final_points(s), covered_points(s))
    assert ref["sides"] == {"left": "start", "right": "end"}
    assert ref["points"]["start"]["xy_px"][0] < 0 and not ref["points"]["start"]["inside_image"]
    assert ref["points"]["end"]["inside_image"]
    row, = rows(s, "x.png", columns(MUTATORS))
    assert row["start_x"] == row["left_x"] < 0 and not row["start_inside_image"]
    assert row["start_covered"] == row["left_covered"] == 1


def test_export_links_panels_and_branches_and_preserves_breaks(tmp_path):
    cfg = (load().only(["panels", "return-loop", "line-breaks"]).set("panels", rows=[1, 1], cols=[2, 2])
           .set("line-breaks", number=[2, 2], length=[0.35, 0.35]))
    out = generate(cfg, 1, 3, tmp_path / "set")
    rec = json.loads((out / "plots.jsonl").read_text(encoding="utf-8"))
    assert rec["image"]["sha256"] == hashlib.sha256((out / rec["path"]).read_bytes()).hexdigest()
    panels = [rec, *rec["panels"]]
    with (out / "labels.csv").open(encoding="utf-8") as f:
        data = list(csv.DictReader(f))
    assert len(data) == 4
    gaps_seen = 0
    for r in data:
        curve = panels[int(r["panel"])]["curves"][int(r["curve"])]
        line = [curve, *curve["branches"]][int(r["branch"])]
        assert (line["axis"], line["panel"]) == (r["axis"], int(r["panel"]))
        ev = line["events"][int(r["event_number"])]
        assert ev["index"] == int(r["event_index"])
        for side in SIDES:
            role = r[f"{side}_recording_role"]
            p = ev["reference"]["points"][role]
            assert p["temperature_C"] == float(r[role + "_C"]) == float(r[side + "_C"])
            for field in ("x", "y", "inside_box", "inside_image", "covered", "in_break"):
                assert r[f"{role}_{field}"] == r[f"{side}_{field}"]
            gap = any(a < p["temperature_C"] < b for a, b in curve["info"]["line-breaks"]["gaps_C"][0])
            assert p["in_break"] == gap == int(r[side + "_in_break"])
            if gap:
                assert [float(r[role + "_x"]), float(r[role + "_y"])] == p["xy_px"]
                gaps_seen += 1
    assert gaps_seen > 0
