"""Compare the actual chain with the documented order and independently seeded streams."""
from dataclasses import replace
from itertools import permutations
from random import Random

import numpy as np
import pytest

import dscgen
from dscgen import MUTATORS, Config, PlotFailed, load, make_plot, pipeline
from dscgen.chain import check_chain, ordered_keys
from dscgen.config import read_yaml
from dscgen.labels import columns, record, rows
from dscgen.scene import Scene

STAGES = ("plot", "events", "curve", "layout", "draw", "image")
STEPS = ("caption", "page text", "neighbour", "footer", "border", "margins", "geometry", "resolution",
         "black-and-white", "specks", "jpeg", None)
ABC = ("record-step", "curve-left-end", "jump")


def priority(m):
    return STAGES.index(m.stage), STEPS.index(m.image_step), m.number if m.order is None else m.order, m.number


def test_independent_plan_including_infinite_ties_and_unspecified_image_step():
    items = list(MUTATORS.values())
    ids = [m._stream_id for m in items]
    assert len(set(ids)) == len(items) and all(type(i) is int and i >= 0 for i in ids)
    assert sorted((m.number, m.key) for m in items if m.stage == "events" and m.order == np.inf) == [
        (27, "cooling"), (28, "return-loop")]
    items.append(replace(MUTATORS["jpeg"], key="after-image", number=999, image_step=None, order=-np.inf))
    Random(147).shuffle(items)
    registry = {m.key: m for m in items}
    plan = tuple(m.key for m in sorted(items, key=priority))
    assert plan[-1] == "after-image"
    assert ordered_keys(registry) == plan
    check_chain(registry, plan, expected=registry)
    for bad, reason in ((["jump", "jump"], "duplicate"), (["unknown"], "unknown")):
        with pytest.raises(ValueError, match=reason):
            ordered_keys(registry, bad)
        with pytest.raises(ValueError, match=reason):
            check_chain(registry, [], expected=bad)


def entropy(m, seed, panel, attempt, tag):
    prefix = [seed] if not panel or m.shared else [seed, 11, panel, attempt]
    return [*prefix, tag, m._stream_id]


def test_probability_is_strict_and_every_value_stream_is_fresh_before_plot():
    cfg = load().only(MUTATORS)
    seed = 41
    items = sorted(MUTATORS.values(), key=priority)
    for panel, attempt in ((0, 0), (1, 2)):
        enabled = [m for m in items if not panel or m.stage != "image"]
        draws = {m.key: np.random.default_rng(entropy(m, seed, panel, attempt, 101)).random() for m in enabled}
        for take in (False, True):
            scene = Scene(cfg, seed)
            scene.panel, scene.attempt = panel, attempt
            if panel:
                scene.key = [seed, 11, panel, attempt]
            for key, u in draws.items():
                cfg.mutators[key]["p"] = float(np.nextafter(u, 1) if take else u)
            selected = pipeline._set_runs(scene, cfg, items)
            assert list(scene.runs) == list(draws)
            assert [r.mutator.key for r in selected] == (list(draws) if take else [])
            for m in enabled:
                run = scene.runs[m.key]
                ref = np.random.default_rng(entropy(m, seed, panel, attempt, 100))
                assert run.applied is take and not run.values and run.settings == cfg.mutators[m.key], m.key
                assert run.rng.bit_generator.state == ref.bit_generator.state, m.key


def observe_calls(monkeypatch, keys):
    calls = []

    def watch(m):
        def apply(scene, run):
            key = scene.panel, scene.attempt, m.key
            calls.append(("start", *key))
            assert scene.applied_keys[-1] == m.key
            m.apply(scene, run)
            calls.append(("end", *key))
        return replace(m, apply=apply)

    for key in keys:
        monkeypatch.setitem(MUTATORS, key, watch(MUTATORS[key]))
    return calls


def assert_calls(calls, scene, expected):
    for phase in ("start", "end"):
        actual = [key for marker, p, a, key in calls if (marker, p, a) == (phase, scene.panel, scene.attempt)]
        assert actual == list(expected), (phase, actual, expected)
        check_chain(MUTATORS, actual, expected=expected)
    assert scene.applied_keys == list(expected)


def test_yaml_and_registry_order_cannot_reorder_actual_calls(tmp_path, monkeypatch):
    cfg = load().only(ABC)
    seed = 5
    plain = make_plot(cfg, seed)
    reference = record(plain, "x.png"), rows(plain, "x.png", columns(MUTATORS))
    calls = observe_calls(monkeypatch, ABC)
    shuffled = list(MUTATORS.items())
    Random(147).shuffle(shuffled)
    monkeypatch.setattr(dscgen, "MUTATORS", dict(shuffled))
    path = tmp_path / "permutation.yaml"
    for order in permutations(ABC):
        shuffled_cfg = cfg.copy()
        shuffled_cfg.mutators = {k: shuffled_cfg.mutators[k] for k in (*order, *cfg.mutators)}
        shuffled_cfg.save(path)
        loaded = Config.from_dict(read_yaml(path))
        assert loaded.on_keys() == list(order)
        calls.clear()
        scene = make_plot(loaded, seed)
        assert_calls(calls, scene, ABC)
        assert scene.output == plain.output
        assert (record(scene, "x.png"), rows(scene, "x.png", columns(MUTATORS))) == reference
    missing = [key for marker, _, _, key in calls if marker == "start" and key != ABC[1]]
    check_chain(MUTATORS, missing)
    with pytest.raises(ValueError, match="missing.*curve-left-end"):
        check_chain(MUTATORS, missing, expected=ABC)


def assert_step_draws(panel):
    run = panel.runs["record-step"]
    rng = np.random.default_rng(entropy(run.mutator, panel.seed, panel.panel, panel.attempt, 100))
    expected = [rng.uniform(*run.settings["step"]) for _ in panel.curves]
    assert run.values["step"] == expected, "wrong recording draws"
    assert run.rng.bit_generator.state == rng.bit_generator.state, "unexpected recording stream consumption"


def test_failed_apply_does_not_leak_into_retry_or_consume_the_preview(monkeypatch):
    keys = ["curve-count", "panels", "record-step", "jump", "axis-thickness", "jpeg"]
    cfg = (load().only(keys).set("curve-count", count=2).set("panels", rows=1, cols=2)
           .set("jump", p=0.5).set("record-step", step=[0.05, 0.1]))
    original = MUTATORS["axis-thickness"]

    def fail_first(scene, run):
        original.apply(scene, run)
        if scene.panel == 1 and scene.attempt == 0:
            raise PlotFailed("retry after a shared draw")

    monkeypatch.setitem(MUTATORS, original.key, replace(original, apply=fail_first))
    calls = observe_calls(monkeypatch, keys)
    scene = make_plot(cfg, 5)
    assert [s.attempt for s in scene.panels] == [0, 1]
    failed = [(kind, k) for kind, p, a, k in calls if (p, a) == (1, 0)]
    assert failed[-1] == ("start", original.key) and ("end", original.key) not in failed
    assert [(p, a) for kind, p, a, k in calls if k == "jpeg" and kind == "start"] == [(0, 0)]
    data = record(scene, "x.jpg")
    assert data["panels"][0]["tries"] == 2
    for s, rec in zip(scene.panels, (data, *data["panels"]), strict=True):
        u = np.random.default_rng(entropy(MUTATORS["jump"], 5, s.panel, s.attempt, 101)).random()
        expected = [k for k in keys if (k != "jump" or u < 0.5) and (k != "jpeg" or not s.panel)]
        assert_calls(calls, s, expected)
        assert rec["applied_keys"] == expected
        assert_step_draws(s)
        rng = np.random.default_rng([5, 100, original._stream_id])
        width = rng.uniform(*cfg.mutators[original.key]["width"])
        assert rec["mutators"][original.key]["width"] == [width]


def test_empty_stages_still_execute_and_fire_pending_hooks(monkeypatch):
    cfg = load().only(["curve-left-end", "curve-spacing", "jpeg"]).set("jpeg", p=0)
    calls = []

    def watch(fn, stage, phase):
        def run(scene, *args):
            calls.append((stage, phase))
            return fn(scene, *args)
        return run

    for stage, (prepare, execute) in pipeline.STAGE_CORE.items():
        monkeypatch.setitem(pipeline.STAGE_CORE, stage,
                            (watch(prepare, stage, "prepare"), watch(execute, stage, "execute")))
    monkeypatch.setattr(pipeline, "_draw_execute", watch(pipeline._draw_execute, "draw", "execute"))
    for key in ("curve-left-end", "curve-spacing"):
        m = MUTATORS[key]
        monkeypatch.setitem(MUTATORS, key, replace(m, apply=watch(m.apply, m.stage, key)))
    on = Scene.on

    def observe(scene, point, fn):
        on(scene, point, watch(fn, "draw", point) if point == "draw_curves" else fn)

    monkeypatch.setattr(Scene, "on", observe)
    scene = make_plot(cfg, 5)
    assert calls == [
        ("plot", "prepare"), ("plot", "execute"), ("events", "prepare"), ("events", "execute"),
        ("curve", "prepare"), ("curve", "curve-left-end"), ("curve", "execute"),
        ("layout", "prepare"), ("layout", "curve-spacing"), ("layout", "execute"),
        ("draw", "prepare"), ("draw", "execute"), ("draw", "draw_curves"),
        ("image", "prepare"), ("image", "execute")]
    assert not scene.runs["jpeg"].applied
    assert scene.applied_keys == ["curve-left-end", "curve-spacing"]
    assert scene.info["curve-spacing"] == "requires at least two curves"
    assert scene.rules.owner("place_vertically") == "layout"
