"""The single chain determines execution, including when input and registry order disagree."""
import json
import random
import re
from copy import copy
from dataclasses import replace
from itertools import combinations, permutations

import pytest

from dscgen import MUTATORS, load, make_plot
from dscgen.chain import check_chain, ordered_keys
from dscgen.mutator import Mutator, MutatorRun
from dscgen.pipeline import _set_runs, _stage
from dscgen.scene import Scene
from dscgen.transitions import main, page

from .helpers import with_test_mutators


def test_check_cli(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["dscgen.transitions", "--check"])
    main()
    assert capsys.readouterr().out.startswith(f"{len(MUTATORS)} steps, ")


def test_chain_coverage_and_skips():
    chain = ordered_keys(MUTATORS)
    assert len(chain) == len(set(chain)) == 123
    assert {MUTATORS[k].number for k in chain} == set(range(1, 124))
    check_chain(MUTATORS, chain, expected=MUTATORS)
    check_chain(MUTATORS, [])
    reversed_registry = dict(reversed(list(MUTATORS.items())))
    assert ordered_keys(reversed_registry) == chain
    for key in chain:
        check_chain(MUTATORS, [key])
        with pytest.raises(ValueError, match="missing"):
            check_chain(MUTATORS, [k for k in chain if k != key], expected=MUTATORS)
    for a, b in zip(chain, chain[1:]):
        with pytest.raises(ValueError, match="must precede"):
            check_chain(MUTATORS, [b, a])


def test_arbitrary_selection_and_argument_order():
    keys = ("cooling", "return-loop", "record-step", "curve-left-end", "jump", "jpeg")
    for n in range(len(keys) + 1):
        for selected in combinations(keys, n):
            for args in permutations(selected):
                assert ordered_keys(MUTATORS, args) == selected
    rng = random.Random(147)
    full = ordered_keys(MUTATORS)
    for n in range(len(full) + 1):
        keys = rng.sample(full, n)
        expected = tuple(k for k in full if k in keys)
        assert ordered_keys(MUTATORS, keys) == expected
        check_chain(MUTATORS, expected, expected=keys)
        if n > 1:
            with pytest.raises(ValueError, match="must precede"):
                check_chain(MUTATORS, reversed(expected))


def test_every_step_can_be_disabled_independently():
    full = ordered_keys(MUTATORS)
    cfg = load().only(full)
    for skip in (None, *full):
        selected = cfg if skip is None else cfg.set(skip, on=False)
        scene = Scene(selected, 19)
        on = [MUTATORS[k] for k in ordered_keys(MUTATORS, reversed(selected.on_keys()))]
        scheduled = _set_runs(scene, selected, on)
        assert tuple(r.mutator.key for r in scheduled) == tuple(k for k in full if k != skip)
        assert not scene.applied_keys and not scene.rules.record()["history"]


def test_later_limits_can_be_read_before_the_draw(monkeypatch):
    cfg = (load().only(["range-place", "range-width", "x-margin"]).set("range-place", middle=[-272, -250])
           .set("range-width", width=[36, 200]).set("x-margin", margin=[0.1, 3]))
    width = MUTATORS["range-width"]

    def observe(scene, m):
        assert scene.applied_keys == ["range-width"]
        for key in ("range-place", "x-margin"):
            later = scene.runs[key]
            assert later.applied and later.settings == cfg.mutators[key] and not later.values
        width.apply(scene, m)

    monkeypatch.setitem(MUTATORS, width.key, replace(width, apply=observe))
    scene = make_plot(cfg, 2)
    assert scene.applied_keys == ["range-width", "range-place", "x-margin"]
    assert [r["owner"] for r in scene.rules.record()["constraints"]] == scene.applied_keys
    assert cfg.mutators["range-place"]["middle"] == [-272, -250]


@pytest.mark.parametrize("keys, reason", [
    (["unknown"], "unknown mutator"), (["jump", "jump"], "duplicate"),
    (["jpeg", "jump"], "must precede"), (["jump", "record-step"], "must precede"),
])
def test_bad_chain(keys, reason):
    with pytest.raises(ValueError, match=reason):
        check_chain(MUTATORS, keys)


def test_bad_registry():
    with pytest.raises(ValueError, match="duplicate item"):
        ordered_keys({**MUTATORS, "new": replace(MUTATORS["jump"], key="new")})
    with pytest.raises(ValueError, match="does not match"):
        ordered_keys({"new": MUTATORS["jump"]})
    with pytest.raises(ValueError, match="NaN"):
        replace(MUTATORS["jump"], order=float("nan"))


def test_actual_calls_in_each_panel_and_image_replay(monkeypatch):
    with with_test_mutators() as cfg, monkeypatch.context() as patch:
        keys = ["test-int", "test-float", "test-panels", "test-per-event", "test-image-column", "test-step-caption"]
        cfg = cfg.only(keys).set("test-per-event", p=0).set("test-panels", rows=1, cols=2)
        cfg.mutators = dict(reversed(list(cfg.mutators.items())))
        observed = []

        def track(apply):
            def run(scene, m):
                observed.append((scene.panel, m.mutator.key))
                # Force the registry of runs into an unrelated order during execution.
                scene.runs = dict(sorted(scene.runs.items(), reverse=True))
                apply(scene, m)
            return run

        for key in keys:
            m = MUTATORS[key]
            patch.setitem(MUTATORS, key, replace(m, apply=track(m.apply)))
        scene = make_plot(cfg, 23)
        per_panel = ["test-panels", "test-float"]
        image = ["test-step-caption", "test-int", "test-image-column"]
        assert observed == [(p, k) for p in (0, 1) for k in per_panel] + [(0, k) for k in image]
        assert scene.applied_keys == per_panel + image
        assert scene.panels[1].applied_keys == per_panel
        for panel in scene.panels:
            check_chain(MUTATORS, panel.applied_keys, expected=[k for k, r in panel.runs.items() if r.applied])
        replay = copy(scene)
        replay.runs = {k: MutatorRun(MUTATORS[k], cfg.mutators[k], scene.seed) for k in reversed(image)}
        _stage(replay, "image")
        assert replay.applied_keys == image
        assert scene.applied_keys == per_panel + image


def test_page_contains_one_complete_chain_and_operation_table():
    probe = Mutator(10001, "probe", "curve", {}, None, title="</script>")
    registry = {probe.key: probe, **MUTATORS}
    html = page(registry)
    assert html.count("</script>") == 1
    data = json.loads(re.search(r"const chain = (.*);", html).group(1))
    items = data["items"]
    assert tuple(item["key"] for item in items) == ordered_keys(registry)
    for item in items:
        m = registry[item["key"]]
        assert (item["title"], item["number"], item["stage"]) == (m.title, m.number, m.stage)
    assert ["record-step", "curve-left-end", "Recording grid"] in data["rules"]
    assert ["panels", "panel-letter"] in [row[:2] for row in data["settings"]]
    assert {row[0] for row in data["settings"] if row[1] == "record-step"} >= {
        "event-number", "step-width.event_drawn", "event-gap.place", "recording.plan"}
    timing = {(before, after) for before, after, _ in data["rules"]}
    assert ("recording.plan", "return-loop.events_placed") in timing
    for label in ("event-temperature", "event-heat", "event-word", "event-letter"):
        fit = f"{label}.draw_curves.draw_final"
        for before in ("legend-place.draw_final", "legend-place.draw_layout", "legend-place.draw_axes",
                       "legend-place.draw_curves.draw_labels.draw_layout", "name-place.layout_done",
                       "names-heading.draw_curves", "direction-arrow.draw_curves"):
            assert (before, fit) in timing
        assert (fit, "direction-arrow.draw_labels.draw_final") in timing
    for words in ("cooling.draw_labels.draw_final", "return-loop.layout_done.draw_labels.draw_final",
                  "direction-arrow.draw_labels.draw_final"):
        assert ("legend-place.draw_axes", words) in timing
    assert all("edges" not in entry for entry in items)
    assert "Skip all" in html and "Included only" in html
