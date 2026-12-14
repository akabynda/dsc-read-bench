"""Runtime dependencies across retries, delegated hooks and future probability gates."""
import numpy as np

from dscgen import MUTATORS, load, make_plot
from dscgen.mutators import event_gap
from dscgen.params import FloatRange
from dscgen.scene import Scene


def test_skipped_breaks_do_not_shorten_the_cut_range():
    cfg = (load().only(["curve-left-end"]).set("curve-left-end", shift=[0, 1])
           .set("line-breaks", number=2, length=0.49))
    seed = 4
    reference = make_plot(cfg, seed)
    c, = reference.curves
    assert np.ptp(c.T) < 0.98 * reference.window.width
    for p in (0, 0.01):
        scene = make_plot(cfg.set("line-breaks", on=True, p=p), seed)
        assert not scene.runs["line-breaks"].applied
        assert scene.applied_keys == reference.applied_keys == ["curve-left-end"]
        assert scene.rules.record() == reference.rules.record(), "inactive breaks changed cut constraints"
        np.testing.assert_array_equal(scene.curves[0].T, c.T)
        assert scene.output == reference.output


def test_grid_preview_replays_the_same_draws_on_a_distinct_stream(monkeypatch):
    cfg = (load().only(["curve-count", "event-gap", "record-step", "return-loop"])
           .set("curve-count", count=2).set("record-step", step=[0.1, 0.2]))
    param = MUTATORS["record-step"].params["step"]
    original = FloatRange.draw
    draws = []

    def observe(self, rng, limits):
        value = original(self, rng, limits)
        if self is param:
            draws.append((rng, value))
        return value

    monkeypatch.setattr(FloatRange, "draw", observe)
    scene = make_plot(cfg, 5)
    run = scene.runs["record-step"]
    preview = draws[0][0]
    assert preview is not run.rng
    assert [rng for rng, _ in draws] == [preview, preview, run.rng, run.rng]
    expected = np.random.default_rng([5, 100, MUTATORS["record-step"]._stream_id]).uniform(0.1, 0.2, 2).tolist()
    assert [value for _, value in draws] == expected * 2
    assert run.values["step"] == expected


def test_every_redrawn_event_replays_subscribers_before_placement(monkeypatch):
    cfg = (load().only(["event-number", "event-gap", "peak-width", "range-width"])
           .set("event-number", count=2).set("event-gap", share=0.5).set("base", event="melting")
           .set("peak-width", width=0.03).set("range-width", width=150))
    draw_centers = event_gap.draw_centers
    on = Scene.on
    observed = []

    def subscribe(scene, point, fn):
        if point != "event_drawn":
            return on(scene, point, fn)
        key = scene.applied_keys[-1]

        def callback(scene, curve, ev, j):
            fn(scene, curve, ev, j)
            observed.append((key, j, ev, ev.p["width_K"]))

        return on(scene, point, callback)

    def retry_once(*args):
        if len(observed) == 4:
            return None
        assert len(observed) == 8
        return draw_centers(*args)

    monkeypatch.setattr(Scene, "on", subscribe)
    monkeypatch.setattr(event_gap, "draw_centers", retry_once)
    monkeypatch.setattr("dscgen.stages.MAX_TRIES", 2)
    curve, = make_plot(cfg, 0).curves
    assert curve.info["event-gap"]["draw"] == [2]
    assert [(key, j, width) for key, j, _, width in observed] == [
        ("peak-width", 0, 3), ("range-width", 0, 4.5),
        ("peak-width", 1, 3), ("range-width", 1, 4.5),
    ] * 2
    events = [ev for _, _, ev, _ in observed[::2]]
    assert len(set(events)) == 4
    assert set(curve.events) == set(events[2:])


def test_same_hook_subscription_takes_effect_only_on_the_next_firing():
    scene = Scene(load(), 1)
    seen = []

    def first(s, *args):
        seen.append("first")
        s.on("axes_ready", lambda *args: seen.append("added"))

    scene.on("axes_ready", first)
    scene.on("axes_ready", lambda *args: seen.append("second"))
    scene.fire("axes_ready", None, {})
    assert seen == ["first", "second"]
    scene.fire("axes_ready", None, {})
    assert seen == ["first", "second", "first", "second", "added"]


def test_skipped_legend_placement_keeps_the_automatic_strip_legend():
    cfg = (load().only(["curve-count", "strips", "name-place"])
           .set("curve-count", count=3).set("name-place", place="letters"))
    seed = 5
    expected = make_plot(cfg, seed)
    changed = []
    for p in (0, 0.25):
        scene = make_plot(cfg.set("legend-place", on=True, p=p), seed)
        assert not scene.runs["legend-place"].applied
        assert scene.applied_keys == expected.applied_keys
        if scene.output != expected.output:
            changed.append(p)
    assert not changed, f"skipped legend placement changed the strip image at p={changed}"
