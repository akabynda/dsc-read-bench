"""Check the documented partial order against the registry without generating plots."""
import re
from dataclasses import replace
from graphlib import CycleError, TopologicalSorter

import pytest

from dscgen import MUTATORS
from dscgen.mutator import STAGES
from dscgen.scene import HOOKS
from dscgen.transitions import DOC, dependencies, registrations

# One parent curve. Branch preparation recurs inside curve execution. axes_ready is local to configure_axes.
PHASES = ("plot", "events", "event_drawn", "events_placed", "curve_prepared", "curve", "truth", "curve_built",
          "layout", "layout_done", "draw", "draw_axes", "draw_curves", "draw_labels", "draw_layout", "draw_final",
          "image")


def index(doc):
    rows = {}
    for line in doc.splitlines():
        if not line.startswith("| ") or line.startswith("| Stage |"):
            continue
        stage, hooks, keys = (field.strip() for field in line.strip("|").split("|"))
        for key in keys.split(", "):
            assert key not in rows, f"duplicate key {key}"
            rows[key] = stage, set() if hooks == "-" else set(hooks.split(", "))
    return rows


def edges(doc):
    for source, _, target in dependencies(doc, MUTATORS):
        yield source, target


def operation(node, registry, hooks):
    key, dot, hook = node.partition(".")
    assert key in registry, f"unknown mutator {key}"
    mutator = registry[key]
    if not dot:
        return mutator.stage, False, mutator.run_order
    assert hook in HOOKS, f"unknown hook {hook}"
    points, deferred = hooks[key]
    assert hook in points, f"no registration for {node}"
    return hook, hook in deferred, mutator.run_order


def check_order(pairs, registry, hooks):
    graph = TopologicalSorter()
    for source, target in pairs:
        graph.add(target, source)
    graph.prepare()  # raises CycleError with a path, even for cycles spanning diagrams
    for source, target in pairs:
        a, late_a, order_a = operation(source, registry, hooks)
        b, late_b, order_b = operation(target, registry, hooks)
        if a == b:
            assert not (late_a or late_b), f"review deferred registration of {source} or {target}"
            assert order_a < order_b, f"priority violation: {source} must precede {target}"
        else:
            assert "axes_ready" not in (a, b), "compare axes_ready only within the same firing"
            assert PHASES.index(a) < PHASES.index(b), f"{target} reads before {source} is ready"


@pytest.fixture(scope="module")
def hooks():
    return {key: registrations(m.apply) for key, m in MUTATORS.items()}


@pytest.fixture(scope="module")
def contracts():
    return list(edges(DOC.read_text(encoding="utf-8")))


def check_registration(key, stage, points):
    for point in points - {"axes_ready"}:
        assert PHASES.index(stage) < PHASES.index(point), f"{key} cannot register in time for {point}"


def test_stage_and_hook_index(hooks):
    assert set(PHASES) | {"axes_ready"} == set(STAGES) | set(HOOKS)
    assert tuple(p for p in PHASES if p in STAGES) == STAGES
    rows = index(DOC.read_text(encoding="utf-8"))
    assert rows.keys() == MUTATORS.keys()
    for key, m in MUTATORS.items():
        stage, points = rows[key]
        assert (stage, points) == (m.stage, hooks[key][0]), key
        assert points <= HOOKS.keys(), key
        check_registration(key, stage, points)


def test_missed_parent_preparation():
    with pytest.raises(AssertionError, match="cannot register in time for curve_prepared"):
        check_registration("step-overshoot", "curve", {"curve_prepared"})


def test_documented_order(contracts, hooks):
    check_order(contracts, MUTATORS, hooks)


@pytest.mark.parametrize("key, changes, target", [
    ("noise-grain", {"order": float("inf")}, "noise-along"),
    ("cooling", {"number": max(m.number for m in MUTATORS.values()) + 1}, "return-loop.event_drawn"),
    ("tick-start", {"order": -1}, "tick-start.draw_labels"),
    ("dpi", {"image_step": "jpeg"}, "two-color"),
])
def test_bad_priority(contracts, hooks, key, changes, target):
    registry = {**MUTATORS, key: replace(MUTATORS[key], **changes)}
    with pytest.raises(AssertionError, match=f"priority violation: .*{re.escape(target)}"):
        check_order(contracts, registry, hooks)


def test_unconstrained_priority(contracts, hooks):
    registry = {**MUTATORS, "noise-level": replace(MUTATORS["noise-level"], order=-1)}
    check_order(contracts, registry, hooks)


@pytest.mark.parametrize("source, target, reason", [
    ("missing", "markers", "unknown mutator"),
    ("markers.missing", "markers", "unknown hook"),
    ("markers.draw_axes", "markers", "no registration"),
    ("direction-arrow.draw_curves", "cooling", "reads before"),
    ("strips.draw_labels", "tick-start.draw_labels", "deferred registration"),
])
def test_bad_reference_or_timing(hooks, source, target, reason):
    with pytest.raises(AssertionError, match=reason):
        check_order([(source, target)], MUTATORS, hooks)


def test_cycle(contracts, hooks):
    with pytest.raises(CycleError):
        check_order([*contracts, ("curve-left-end", "record-step")], MUTATORS, hooks)


def test_malformed_arrow():
    with pytest.raises(ValueError, match="bad dependency"):
        list(edges("```mermaid\nflowchart TD\n  a -> b\n```\n"))
