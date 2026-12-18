"""Visual event identities, independent appearances and the physical CSV contract."""
import csv
import json

import numpy as np
import pytest

from dscgen import MUTATORS, generate, load, make_plot
from dscgen.appearances import POLICY
from dscgen.labels import columns, record, rows


def appearances(panel):
    for curve in [*panel["curves"], *panel["appearances"]]:
        for line in [curve, *curve["branches"]]:
            for event in line["events"]:
                if event["drawn"]:
                    yield line, event


def test_generation_retains_visual_provenance_without_duplicating_physical_answers(tmp_path):
    cfg = (load().only(["calculated-curve", "zoom-panel"]).set("base", event="melting")
           .set("calculated-curve", height=.8, shift=.2).set("zoom-panel", length=4))
    out = generate(cfg, 1, 1002, tmp_path / "set")
    rec = json.loads((out / "plots.jsonl").read_text(encoding="utf-8"))
    with (out / "labels.csv").open(newline="", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 1
    assert rec["image"]["table"] == "measured"
    assert rec["image"]["appearances"] == POLICY
    assert len(rec["curves"]) == 1 and len(rec["appearances"]) == 3
    data = {}
    for line, event in appearances(rec):
        p = event["provenance"]
        data[p["signal"], p["view"]] = event
        assert p["event_id"] == f"{p['signal']}/0/0/0/0"
        assert p["derived_from"] == ("measured/0/0/0/0" if p["signal"] == "calculated" else None)
        assert not event["reference"]["points"]["peak"]["hidden"]
    assert len(data) == 4
    for kind in ("measured", "calculated"):
        a, b = data[kind, "original"], data[kind, "zoom-panel"]
        assert a["truth"] == b["truth"]
        assert a["reference"]["points"]["peak"]["xy_px"] != b["reference"]["points"]["peak"]["xy_px"]
        assert a["reference"]["area_px2"] != b["reference"]["area_px2"]
    ref = data["measured", "original"]
    calc = data["calculated", "original"]
    assert calc["truth"]["peak_C"] == pytest.approx(ref["truth"]["peak_C"] + .2 * ref["width_K"], abs=.011)
    assert calc["truth"]["dH"] == pytest.approx(.8 * ref["truth"]["dH"], rel=1e-5)


def test_separate_views_never_merge_events_or_ordinary_annotations():
    cfg = (load().only(["inset", "zoom-fragment", "inset-other", "second-quantity", "rotation"])
           .set("base", event="glass_transition").set("rotation", angle=7))
    scene = make_plot(cfg, 1002, strict=False)
    rec = record(scene, "x.png", include_appearances=True)
    table = rows(scene, "x.png", columns(MUTATORS), include_appearances=True)
    assert len(rows(scene, "x.png", columns(MUTATORS))) == 1
    assert rec["image"]["table"] == "all"
    ids = set()
    for (line, event), row in zip(appearances(rec), table, strict=True):
        assert row["curve"] == line["index"] and row["axis"] == line["axis"]
        p = event["provenance"]
        ids.add(p["event_id"])
        assert p["view"] == ("original" if line["axis"] == "main" else line["axis"])
        assert event["reference"]["area_frac"] is None
        assert event["reference"]["points"]["tg"]["xy_px"] == [row["tg_x"], row["tg_y"]]
    assert len(ids) == 1
    assert {row["axis"] for row in table} == {"main", "inset", "zoom-fragment"}


def test_views_of_a_multi_panel_return_have_unambiguous_source_ids():
    cfg = (load().only(["return-loop", "panels", "inset"]).set("panels", rows=2, cols=1)
           .set("inset", length=60).set("base", event="crystallization"))
    rec = record(make_plot(cfg, 124, strict=False), "x.png")
    parents = set()
    for panel in [rec, *rec["panels"]]:
        seen = {}
        for line, event in appearances(panel):
            key = event["provenance"]["event_id"]
            seen.setdefault(key, set()).add(line["axis"])
        assert len(seen) == 2 and all(v == {"main", "inset"} for v in seen.values())
        assert not parents.intersection(seen)
        parents.update(seen)


def test_zoom_copies_the_signal_without_copying_annotation_artists():
    cfg = (load().only(["event-temperature", "direction-arrow", "calculated-curve", "zoom-panel"])
           .set("base", event="melting", noise="medium")
           .set("calculated-curve", height=.72, shift=.2).set("zoom-panel", length=4))
    scene = make_plot(cfg, 1002, strict=False)
    original, = scene.curves
    assert "event-temperature" in original.drawn_events[0].info
    assert "direction-arrow" in original.info
    assert len(scene.appearances) == 3
    for line in scene.appearances:
        event, = line.drawn_events
        assert "event-temperature" not in event.info and "direction-arrow" not in line.info
        if line.calculated:
            assert event.info["calculated-curve"]["height_factor"] == .72
            assert not np.any(line.noise_values)
            np.testing.assert_array_equal(line.noisy, line.clean)
            np.testing.assert_array_equal(line.y_clean, line.y)
            np.testing.assert_array_equal(line.y, line.handle.get_ydata())
