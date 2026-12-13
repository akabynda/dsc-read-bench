"""Check the layered path model independently of plot generation."""
import json
import re
from dataclasses import replace

import pytest

from dscgen import MUTATORS
from dscgen.mutator import STAGES, Mutator
from dscgen.transitions import RISKS, check_coverage, check_path, edges, layers, orders_apply, page


def test_all_transitions():
    groups = layers(MUTATORS)
    arrows = set(edges(groups))
    stage = {"START": -1, "END": len(STAGES)}
    stage.update({f"{s}:Ø": i for i, s in enumerate(STAGES)})
    stage.update({key: STAGES.index(m.stage) for key, m in MUTATORS.items()})
    assert set().union(*arrows) == set(stage)
    for a in stage:
        for b in stage:
            peers = stage[a] == stage[b] and a != b and a in MUTATORS and b in MUTATORS
            assert ((a, b) in arrows) == (peers or stage[b] == stage[a] + 1), (a, b)
    assert check_coverage(groups, MUTATORS) == len(arrows) == len(list(edges(groups)))


def test_empty_stages():
    groups = layers({})
    assert check_coverage(groups, {}) == len(STAGES) + 1
    check_path(["START", *(f"{stage}:Ø" for stage in STAGES), "END"], set(edges(groups)))


@pytest.mark.parametrize("path", [[], ["plot:Ø", "END"], ["START", "plot:Ø"]])
def test_missing_endpoint(path):
    with pytest.raises(ValueError, match="START and END"):
        check_path(path, edges(layers(MUTATORS)))


def test_new_and_missing_keys():
    probe = Mutator(10001, "probe", "curve", {}, None, title="</script>")
    registry = {**MUTATORS, probe.key: probe}
    with pytest.raises(ValueError, match="probe"):
        check_coverage(layers(MUTATORS), registry)
    groups = layers(registry)
    check_coverage(groups, registry)
    assert ("events:Ø", "probe") in set(edges(groups))
    html = page(registry)
    assert html.count("</script>") == 1
    data = json.loads(re.search(r"const graph = (.*);", html).group(1))
    assert data["layers"] == groups and data["items"]["probe"]["title"] == probe.title
    assert data["edges"] == len(set(edges(groups)))
    assert ["noise-grain", "noise model", "noise-along"] in data["dependencies"]
    assert ["noise-grain", "noise-along"] in data["precedence"]
    assert ["name-text", "name-place.layout_done"] not in data["precedence"]
    assert data["items"]["dpi"]["stepIndex"] < data["items"]["jpeg"]["stepIndex"]
    assert data["items"]["stretch"]["stepIndex"] == data["items"]["rotation"]["stepIndex"]
    assert {tuple(group): note for group, note in data["risks"]} == RISKS


def test_known_risks():
    assert ("line-breaks", "x-unit") in RISKS
    for keys, note in RISKS.items():
        assert len(set(keys)) == len(keys) >= 2 and set(keys) <= MUTATORS.keys() and note


@pytest.mark.parametrize("source, target", [
    ("noise-grain", "noise-along"),
    ("right-scale.draw_axes", "line-breaks.draw_axes"),
    ("line-breaks.layout_done", "markers.layout_done"),
    ("tick-step.draw_labels", "tick-start.draw_labels"),
    ("tick-step.axes_ready", "tick-start.axes_ready"),
])
def test_same_stage_precedence(source, target):
    assert orders_apply(source, target, MUTATORS)


@pytest.mark.parametrize("source, target", [
    ("curve-count", "event-number"),  # different stages
    ("name-text", "name-place.layout_done"),  # apply and a callback
    ("right-scale.draw_axes", "line-breaks.layout_done"),  # different callbacks
    ("right-scale.draw_labels", "strips.draw_labels"),  # deferred
])
def test_operation_order_does_not_constrain_path(source, target):
    assert not orders_apply(source, target, MUTATORS)


def test_both_directions_and_fixed_order():
    groups = layers(MUTATORS)
    arrows = set(edges(groups))
    first = ["START", "plot:Ø", "events:Ø"]
    last = ["layout:Ø", "draw:Ø", "image:Ø", "END"]
    keys = ["noise-grain", "noise-along"]
    for order in (keys, keys[::-1]):
        check_path(first + order + last, arrows)
    check_path(first + ["noise-grain", "noise-along", "base-slope"] + last, edges(groups))
    assert [k for k in groups["curve"] if k in keys] == keys
    # Image step precedes the within-step priority.
    early = replace(MUTATORS["jpeg"], order=-1)
    assert layers({"jpeg": early, "dpi": MUTATORS["dpi"]})["image"] == ["dpi", "jpeg"]


@pytest.mark.parametrize("middle", [
    [], ["unknown"], ["curve:Ø", "noise-grain"], ["noise-along", "curve:Ø"],
    ["noise-grain", "noise-grain"], ["noise-grain", "noise-along", "noise-grain"],
    ["noise-grain", "peak-width", "noise-along"],
])
def test_bad_path(middle):
    path = ["START", "plot:Ø", "events:Ø", *middle, "layout:Ø", "draw:Ø", "image:Ø", "END"]
    with pytest.raises(ValueError):
        check_path(path, set(edges(layers(MUTATORS))))
