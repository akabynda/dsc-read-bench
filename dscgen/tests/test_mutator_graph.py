"""Operation timing in the one chain, including callbacks registered from other callbacks."""
from dataclasses import replace

import pytest

from dscgen import MUTATORS, load, make_plot, recording
from dscgen.mutator import STAGES
from dscgen.mutators import event_gap
from dscgen.scene import HOOKS, Scene
from dscgen.transitions import DOC, PHASES, dependencies, operation_order


@pytest.fixture(scope="module")
def doc():
    return DOC.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def ranks():
    return operation_order(MUTATORS)


def test_timing_contracts(doc, ranks):
    assert set(PHASES) | {"axes_ready"} == set(STAGES) | set(HOOKS) | {"place", "branch_prepared", "recording.plan"}
    assert tuple(p for p in PHASES if p in STAGES) == STAGES
    rows = {(a, b) for a, b, _ in dependencies(doc, ranks)}
    assert ("right-scale.draw_axes", "line-breaks.draw_axes") in rows
    assert ("line-breaks.layout_done", "markers.layout_done") in rows
    assert ("curve-spacing", "strips") in rows
    assert ("right-scale", "strips") in rows
    assert ("record-step", "curve-left-end") in rows
    assert ("curve-left-end", "jump") in rows
    assert ("return-loop.event_drawn", "event-gap.place") in rows
    assert ("event-gap.place", "recording.plan") in rows
    assert ("recording.plan", "return-loop.events_placed") in rows
    assert ("recording.plan", "record-step") in rows
    assert ("cooling", "step-width.event_drawn") in rows
    assert ("legend-frame.draw_curves", "text-backing.draw_labels.draw_final") in rows
    assert ("peak-line.draw_final", "area-hatch.draw_final") in rows
    assert ("panels", "panel-letter") in rows
    assert ("range-width", "range-place") in rows
    assert ("range-place", "x-margin") in rows
    assert ("curve-left-end", "line-breaks") in rows
    assert ("curve-thickness", "second-quantity") in rows
    assert ("strips.draw_curves", "rate-text.draw_final") in rows
    assert ("title-distance.draw_layout", "title-distance.draw_final") in rows
    assert ("name-place", "zoom-fragment.draw_curves") in rows
    assert ("name-place.draw_final", "zoom-fragment.draw_labels.draw_final") in rows
    for words in ("cooling.draw_labels.draw_final", "return-loop.layout_done.draw_labels.draw_final",
                  "direction-arrow.draw_labels.draw_final"):
        assert (words, "zoom-fragment.draw_labels.draw_final") in rows
        for before in ("legend-place.draw_final", "legend-place.draw_layout",
                       "legend-place.draw_curves.draw_labels.draw_layout", "event-arrow.draw_final",
                       "inset.draw_final", "inset-other.draw_final", "zoom-fragment.draw_labels"):
            assert (before, words) in rows
    assert ("event-arrow.draw_curves", "zoom-fragment.draw_curves") in rows
    assert ("inset.draw_final", "inset-other.draw_final") in rows
    for key in ("inset", "inset-other"):
        for before in ("event-arrow.draw_final", "zoom-fragment.draw_labels", "rate-text.draw_final"):
            assert (before, f"{key}.draw_final") in rows
    for label in LABELS:
        assert (label, "font-size.draw_axes") in rows
        assert ("font-size.draw_axes", f"{label}.draw_curves") in rows
        for key in ("inset", "inset-other"):
            assert (f"{label}.draw_curves", f"{key}.draw_final") in rows
            assert (f"{key}.draw_final", f"{label}.draw_curves.draw_final") in rows
        assert (f"{label}.draw_curves", "zoom-fragment.draw_curves") in rows
        assert ("event-arrow.draw_final", f"{label}.draw_curves.draw_final") in rows
        assert (f"{label}.draw_curves.draw_final", "cooling.draw_labels.draw_final") in rows
        assert (f"{label}.draw_curves.draw_final", "return-loop.layout_done.draw_labels.draw_final") in rows
        assert (f"{label}.draw_curves.draw_final", "direction-arrow.draw_labels.draw_final") in rows


def test_future_settings_are_separate_from_calls(doc, ranks):
    rows = {(a, b) for a, b, _ in dependencies(doc, ranks, settings=True)}
    assert {("range-width", "range-place"), ("range-place", "x-margin"), ("panels", "panel-letter"),
            ("curve-left-end", "line-breaks")} <= rows
    assert {later for reader, later in rows if reader == "event-number"} == {
        "event-gap", "event-shift", "peak-width", "step-width", "peak-skew", "peak-foot-left",
        "step-overshoot", "cooling", "return-loop", "record-step"}
    for op in ("step-width.event_drawn", "event-gap.place", "recording.plan"):
        assert (op, "record-step") in rows
    with pytest.raises(ValueError, match="expected a mutator key"):
        dependencies("| Reader | Later item | Input |\n| event-number | step-width.event_drawn | width |",
                     ranks, settings=True)
    with pytest.raises(ValueError, match="must precede"):
        dependencies(doc.replace("| panels | panel-letter | Reserve", "| panel-letter | panels | Reserve"),
                     ranks, settings=True)


@pytest.mark.parametrize("key, changes", [
    ("noise-grain", {"order": float("inf")}),
    ("cooling", {"number": 124}),
    ("tick-start", {"order": -1}),
    ("dpi", {"image_step": "jpeg"}),
    ("jump", {"order": 0}),
    ("right-scale", {"order": 36}),
    ("markers", {"order": 1}),
    ("curve-spacing", {"order": 63}),
    ("event-letter", {"order": 102}),
    ("rate-text", {"order": 100}),
    ("inset-other", {"order": 97}),
    ("area-hatch", {"order": 91}),
    ("range-place", {"order": 22}),
    ("step-overshoot", {"stage": "curve"}),
])
def test_bad_order_or_late_registration(doc, key, changes):
    registry = {**MUTATORS, key: replace(MUTATORS[key], **changes)}
    with pytest.raises(ValueError, match="must precede|cannot register in time"):
        dependencies(doc, operation_order(registry))


@pytest.mark.parametrize("row, reason", [
    ("", "missing operation"),
    ("| missing | markers | count |", "unknown operation"),
    ("| markers.draw_axes | markers | axes |", "unknown operation"),
    ("| tick-step.axes_ready | tick-start.draw_labels | axes |", "same firing"),
    ("| event-temperature.draw_final | jpeg | labels |", "unknown operation"),
    ("| cooling.draw_final | jpeg | words |", "unknown operation"),
    ("| event-temperature.draw_curves.draw_final | event-arrow.draw_final | labels |", "must precede"),
    ("| curve-left-end | record-step | grid |", "must precede"),
    ("| a | b |", "bad dependency"),
])
def test_invalid_operation(row, reason, ranks):
    with pytest.raises(ValueError, match=reason):
        dependencies(row, ranks)


@pytest.fixture
def trace(monkeypatch):
    """Observe actual callback invocations with the source that scheduled each one."""
    original = Scene.on
    calls, stack = [], []

    def observe(scene, point, fn):
        owner = stack[-1] if stack else scene.applied_keys[-1]

        def callback(scene, *args):
            branch = point == "curve_prepared" and args[0].branch
            name = owner + "." + ("branch_prepared" if branch else point)
            calls.append(name)
            stack.append(name)
            try:
                return fn(scene, *args)
            finally:
                stack.pop()

        original(scene, point, callback)

    monkeypatch.setattr(Scene, "on", observe)
    return calls


LABELS = ("event-temperature", "event-heat", "event-word", "event-letter")


@pytest.mark.parametrize("key", LABELS)
def test_label_refit_is_deferred_until_after_exact_arrow_length(key, trace, ranks):
    cfg = (load().only([key, "zoom-fragment", "event-arrow"]).set("base", event="melting")
           .set("event-temperature", peak="top", unit="no", rotation="horizontal")
           .set("zoom-fragment", arrow="yes"))
    make_plot(cfg, 5)
    assert trace == [f"{key}.draw_curves", "event-arrow.draw_curves", "zoom-fragment.draw_curves",
                     "zoom-fragment.draw_labels", "event-arrow.draw_final", f"{key}.draw_curves.draw_final",
                     "zoom-fragment.draw_labels.draw_final"]
    assert trace == sorted(trace, key=ranks.get)


def test_parent_and_branch_timing(trace, monkeypatch, ranks):
    place = event_gap.place_apart
    plan = recording.plan

    def observe(*args):
        trace.append("event-gap.place")
        return place(*args)

    def preview(scene, refine_peak):
        trace.append("recording.plan")
        run = scene.runs["record-step"]
        state = run.rng.bit_generator.state
        assert run.applied and "record-step" not in scene.applied_keys
        plan(scene, refine_peak)
        assert run.rng.bit_generator.state == state and not run.values

    monkeypatch.setattr(recording, "plan", preview)
    monkeypatch.setattr(event_gap, "place_apart", observe)
    keys = ["event-gap", "range-width", "step-overshoot", "return-loop", "direction-arrow", "record-step"]
    cfg = load().only(keys).set("range-width", width=100).set("base", event="glass_transition")
    s = make_plot(cfg, 5)
    assert len(s.curves[0].branches) == 1
    assert trace.index("range-width.event_drawn") < trace.index("event-gap.place") < trace.index("recording.plan")
    assert trace.index("recording.plan") < trace.index("return-loop.events_placed")
    assert s.applied_keys.count("record-step") == 1 and s.runs["record-step"].values["step"]
    assert trace.index("step-overshoot.branch_prepared") < trace.index("return-loop.branch_prepared")
    assert trace.index("direction-arrow.draw_curves") < trace.index("return-loop.layout_done.draw_labels")
    assert "return-loop.layout_done.draw_labels.draw_final" in trace
    assert trace == sorted(trace, key=ranks.get)


def test_strip_limits_and_tick_wrappers(trace, ranks):
    keys = ["curve-count", "curve-spacing", "strips", "right-scale", "line-breaks", "markers",
            "x-unit", "tick-step", "tick-start"]
    make_plot(load().only(keys).set("curve-count", count=2), 5)
    assert trace.index("right-scale.draw_axes") < trace.index("line-breaks.draw_axes")
    assert trace.index("line-breaks.layout_done") < trace.index("markers.layout_done")
    assert trace.index("strips.draw_axes") < trace.index("right-scale.draw_curves")
    assert trace.index("tick-start.draw_labels") < trace.index("strips.draw_curves.draw_labels")
    assert trace == sorted(trace, key=ranks.get)


@pytest.mark.parametrize("direction, final", [
    ("cooling", "cooling.draw_labels.draw_final"),
    ("return-loop", "return-loop.layout_done.draw_labels.draw_final"),
])
def test_direction_words_follow_final_label_fit(direction, final, trace, ranks):
    cfg = (load().only([direction, "plot-title-visible", "event-letter"])
           .set("plot-title-visible", template="none").set("base", event="melting"))
    s = make_plot(cfg, 5)
    assert all(line.direction_marks for line in s.curves[0].lines)
    assert trace.index("event-letter.draw_curves.draw_final") < trace.index(final)
    assert trace == sorted(trace, key=ranks.get)


def test_legend_and_chord_order(trace, ranks):
    keys = ["legend-frame", "text-backing", "peak-line", "area-hatch"]
    make_plot(load().only(keys).set("base", event="melting"), 4)
    assert trace.index("legend-frame.draw_curves") < trace.index("text-backing.draw_labels.draw_final")
    assert trace.index("peak-line.draw_final") < trace.index("area-hatch.draw_final")
    assert trace == sorted(trace, key=ranks.get)
