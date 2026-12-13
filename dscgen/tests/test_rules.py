"""Rule changes, conditional ranges and per-panel export."""
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from dscgen import MUTATORS, PlotFailed, load, make_plot
from dscgen.labels import record
from dscgen.mutator import Mutator, MutatorRun
from dscgen.mutators.zoom_fragment import choose
from dscgen.rules import Rules
from dscgen.visibility_raster import _replay


def test_closed_intersections_are_local_and_only_stricter_limits_are_recorded():
    rules = Rules()
    request = [2, 6]
    assert rules.constrain("a", "width", request, (0, 6), "fits") == (2, 6)
    assert rules.constrain("a", "width", request, (4, 5), "room", curve=1) == (4, 5)
    assert rules.constrain("a", "width", request, (-math.inf, 2), "edge", curve=2) == (2, 2)
    assert request == [2, 6]
    first, second = json.loads(json.dumps(rules.record(), allow_nan=False))["constraints"]
    assert first == dict(owner="a", parameter="width", requested=[2, 6], allowed=[4, 5],
                         effective=[4, 5], reason="room", scope={"curve": 1})
    assert second["allowed"] == ["-inf", 2] and second["effective"] == [2, 2]


@pytest.mark.parametrize("allowed", [(7, 8), (3, 2), (math.nan, 3)])
def test_impossible_or_invalid_range_identifies_draw_and_scope(allowed):
    rules = Rules()
    with pytest.raises(PlotFailed, match=r"a.width.*requested.*allowed.*no room.*curve.*1"):
        rules.constrain("a", "width", (2, 6), allowed, "no room", curve=1)
    assert rules.record()["constraints"] == []


def test_unchanged_rules_keep_their_owner_and_placement_wrappers_are_ordered():
    cfg = (load().only(["range-width", "curve-count", "event-shift", "height-ratio",
                        "curve-spacing", "strips", "y-offset", "y-sign"])
           .set("curve-count", count=2).set("range-width", width=70).set("height-ratio", ratio=0.1))
    scene = make_plot(cfg, 0)
    rules = scene.rules
    assert rules.margin_K == 0 and rules.owner("margin_K") == "event-shift"  # scaling zero is a no-op
    assert rules.lift_ratio == 0.1 and rules.owner("lift_ratio") == "height-ratio"
    assert rules.place_lone_event and rules.owner("place_lone_event") == "range-width"
    assert scene.runs["curve-spacing"].values["screen_spacing_overridden"]
    history = json.loads(json.dumps(rules.record(), allow_nan=False))["history"]
    placement = [e for e in history if e["name"] == "place_vertically"]
    owners = ["layout", "curve-spacing", "strips", "y-offset", "y-sign"]
    assert [e["owner"] for e in placement] == owners
    assert [e["replaces"] for e in placement] == [None, *owners[:-1]]
    assert all(isinstance(e["callback"], str) for e in placement)


def test_called_without_changing_a_rule():
    scene = make_plot(load().only(["curve-spacing", "strips"]), 0)
    assert scene.applied_keys == ["curve-spacing", "strips"]
    assert scene.rules.owner("place_vertically") == "layout"
    assert not any(e["owner"] in scene.applied_keys for e in scene.rules.record()["history"])


def test_zoom_needs_two_finite_samples_before_drawing_length():
    scene = SimpleNamespace(runs={}, rules=Rules())
    line = SimpleNamespace(T=np.arange(4), y=np.array([0, np.nan, 2, 3]), axes_name="strip 0", index=2, branch=1)
    event = SimpleNamespace(index=3, center=0, p={"width_K": 2})
    settings = dict(p=1, length=[1.1, 3], magnification=[2, 4])
    m = MutatorRun(MUTATORS["zoom-fragment"], settings, seed=3)
    _, _, length, _ = choose(scene, m, [(line, event)])
    bound, = scene.rules.record()["constraints"]
    assert bound["parameter"] == "length" and bound["effective"] == [2, 3] and 2 <= length <= 3
    assert bound["scope"] == dict(axis="strip 0", curve=2, branch=1, event=3)


def test_zoom_records_the_chosen_event_and_the_actual_magnification_range():
    cfg = (load().only(["curve-count", "event-number", "strips", "zoom-fragment"])
           .set("curve-count", count=2).set("event-number", count=2).set("strips", scales="one scale")
           .set("zoom-fragment", length=[1.1, 20], magnification=[1.01, 100]))
    scene = make_plot(cfg, 0)
    values = scene.runs["zoom-fragment"].values
    entry, = [e for e in scene.rules.record()["constraints"] if e["parameter"] == "magnification"]
    assert entry["owner"] == "zoom-fragment" and "fixed one scale" in entry["reason"]
    assert entry["effective"] == values["magnification_range"][0]
    assert entry["effective"][0] <= values["magnification"][0] <= entry["effective"][1] < 100
    assert [entry["scope"][k] for k in ("curve", "branch", "event")] == values["event"][0]
    assert entry["scope"]["length"] == values["length"][0]


def test_replay_does_not_change_panel_rules_or_the_order_of_calls(monkeypatch):
    def probe(scene, m):
        for panel in scene.panels:
            rules = panel.rules
            rules.set("probe", "passes", getattr(rules, "passes", 0) + 1)
            rules.constrain("probe", "length", (0, 3), (0, 1), "test", panel=panel.panel)

    cfg = load().only(["panels", "event-shift"]).set("panels", rows=1, cols=2)
    monkeypatch.setitem(MUTATORS, "probe", Mutator(9311, "probe", "image", {}, probe))
    scene = make_plot(cfg.update({"mutators": {"probe": {"on": True, "p": 1}}}), 5)
    assert _replay(scene, scene.png) == scene.output
    data = json.loads(json.dumps(record(scene, "plot.png"), allow_nan=False))
    assert data["applied_keys"] == ["panels", "event-shift", "probe"]
    assert data["panels"][0]["applied_keys"] == ["panels", "event-shift"]
    for i, panel in enumerate([data, *data["panels"]]):
        assert scene.panels[i].rules.passes == 1
        bound, = panel["rules"]["constraints"]
        assert bound["scope"] == {"panel": i}
        assert panel["rules"]["history"][-1] == dict(owner="probe", name="passes", replaces=None, value=1)
