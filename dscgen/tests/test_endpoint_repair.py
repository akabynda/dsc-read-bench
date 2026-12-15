"""A failed text check may be repaired before the normal placement pass."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.transforms import IdentityTransform

from dscgen import MUTATORS, PlotFailed, inspect_geometry, load, readability
from dscgen.texts import Texts, text_box


@pytest.fixture
def collision():
    fig = Figure(figsize=(4, 3), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((.1, .1, .8, .8), xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    run = SimpleNamespace(values={"place": ["start"]})
    scene = SimpleNamespace(axes={"main": ax}, axes_meta={"main": {"panel": 0}}, panel=0,
                            spec=SimpleNamespace(names="custom"), runs={"name-place": run})
    scene.texts = Texts(scene)
    label = ax.annotate("Sample A", (.05, .5), xytext=(0, 7), textcoords="offset points", va="center")
    rate = ax.annotate("10 K/min", label.xy, xytext=(0, 4), textcoords="offset points", va="bottom")
    scene.texts.add("curve names", label, 0)
    scene.texts.rate_labels = [scene.texts.add("other", rate, 0)]
    yield scene, fig, label, rate
    fig.clear()


@pytest.mark.parametrize("dpi", [100, 137, 150])
def test_repair_keeps_the_start_and_stack_gaps(collision, dpi):
    scene, fig, label, rate = collision
    with pytest.raises(readability._TextCollision):
        readability._check([scene], fig, None)
    readability.check_readability([scene], fig, dpi)
    assert fig.dpi == 100
    assert label.xy == rate.xy == (.05, .5) and label.xyann[0] == rate.xyann[0] == 0
    assert scene.texts.owner_detail(label) == scene.texts.owner_detail(rate) == (0, None, 0)
    for d in (100, dpi):
        fig.set_dpi(d)
        renderer = fig.canvas.get_renderer()
        fig.draw(renderer)
        y = label.axes.transData.transform(label.xy)[1]
        name, speed = [text_box(a, renderer) for a in (label, rate)]
        assert name.y1 + 2 * d / 72 <= speed.y0 + 1e-8
        for box, gap in ((name, 2), (speed, 4)):
            assert gap * d / 72 - 1e-8 <= max(y - box.y1, box.y0 - y) <= 2 * box.height
        assert len(readability._check([scene], fig, None)) == 2


@pytest.mark.parametrize("warn", [False, True])
def test_failed_export_trial_restores_offsets_and_reports_original_contact(collision, warn):
    scene, fig, label, rate = collision
    # These two fixed labels meet at export only, after the first pair has been repaired.
    label.axes.text(.5, .5, "X")
    label.axes.text(300, 225, "X", transform=IdentityTransform())
    with pytest.raises(readability._TextCollision) as original:
        readability._check([scene], fig, None)
    if warn:
        scene.layout_warnings = []
        readability.check_readability([scene], fig, 150)
        assert scene.layout_warnings == [dict(panel=0, code="text-collision", reason=str(original.value),
                                              rule="text-text")]
    else:
        with pytest.raises(PlotFailed) as exc:
            readability.check_readability([scene], fig, 150)
        assert str(exc.value) == str(original.value)
    assert fig.dpi == 100 and label.xyann == (0, 7) and rate.xyann == (0, 4)


def test_warning_mode_does_not_hide_a_later_cut_glyph(collision):
    scene, fig, label, _ = collision
    scene.layout_warnings = []
    label.axes.text(1.2, .8, "off plot")
    with pytest.raises(PlotFailed, match="text outside canvas"):
        readability.check_readability([scene], fig, 150)
    assert not scene.layout_warnings and fig.dpi == 100


def test_unrelated_export_error_propagates_after_rollback(collision, monkeypatch):
    scene, fig, label, rate = collision
    scene.layout_warnings = []
    check = readability._check

    def reject(scenes, fig, moved):
        if fig.dpi == 150:
            assert (label.xyann, rate.xyann) != ((0, 7), (0, 4))
            raise PlotFailed("unrelated layout error")
        return check(scenes, fig, moved)

    monkeypatch.setattr(readability, "_check", reject)
    with pytest.raises(PlotFailed, match="unrelated layout error"):
        readability.check_readability([scene], fig, 150)
    assert not scene.layout_warnings and fig.dpi == 100
    assert label.xyann == (0, 7) and rate.xyann == (0, 4)


def _opposite_directions():
    settings = {"cooling": {}, "direction-arrow": {}, "y-margin": {}, "area-hatch": {}, "font-weight": {},
                "curve-count": {"count": 2}, "name-place": {"place": "end"}, "rate-text": {"place": "at each curve"}}
    return load().only(settings).update({"mutators": settings})


def test_cooling_start_and_heating_end_on_same_side():
    report = inspect_geometry(_opposite_directions(), 129840339)
    assert report["status"] == "ok" and report["plot_failure"] is None
    assert [c["dpi"] for c in report["checks"]] == [100, 150]
    assert not any(c["contacts"] for c in report["checks"])
    assert {move["kind"] for move in report["adjustments"]} >= {"name", "rate"}


def test_two_colliding_endpoint_stacks_are_repaired_together(collision):
    scene, fig, first, rate = collision
    ax = first.axes
    second = ax.annotate("Sample B", (.95, .5), xytext=(0, 7), textcoords="offset points", va="center", ha="right")
    other = ax.annotate("20 K/min", second.xy, xytext=(0, 4), textcoords="offset points", va="bottom", ha="right")
    scene.texts.add("curve names", second, 1)
    scene.texts.rate_labels.append(scene.texts.add("other", other, 1))
    readability.check_readability([scene], fig, 150)
    assert fig.dpi == 100
    for d in (100, 150):
        fig.set_dpi(d)
        assert len(readability._check([scene], fig, None)) == 4
        for label, speed in ((first, rate), (second, other)):
            name, number = [text_box(a, fig.canvas.get_renderer()) for a in (label, speed)]
            assert number.y0 - name.y1 >= 2 * d / 72 - 1e-8


@pytest.mark.parametrize("key, seed", [("names-heading", 1), ("direction-arrow", 129840339)])
def test_unresolved_contact_keeps_the_other_panel_eligible(monkeypatch, key, seed):
    original = MUTATORS[key]
    if key == "names-heading":
        cfg = (load().only(["panels", "curve-count", "name-place", key]).set("panels", rows=1, cols=2)
               .set("curve-count", count=3).set("name-place", place="letters"))
    else:
        # A text collision on the first panel requires the initial endpoint repair as well.
        cfg = _opposite_directions().set("panels", on=True, rows=1, cols=2)
    clean = inspect_geometry(cfg, seed, strict=False)

    def collide(scene, fig, axes):
        if scene.panel == 1:
            ax = axes["main"]
            for _ in range(2):
                ax.text(.5, .2, "AAA", transform=ax.transAxes)

    def apply(scene, run):
        original.apply(scene, run)
        scene.on("draw_final", collide)

    monkeypatch.setitem(MUTATORS, key, replace(original, apply=apply))
    warned = inspect_geometry(cfg, seed, strict=False)
    moves = [m for m in clean["adjustments"] if m["panel"] == 0]
    assert moves and [m for m in warned["adjustments"] if m["panel"] == 0] == moves
    assert warned["status"] == "warning" and all(w["panel"] == 1 for w in warned["layout_warnings"])
    assert warned["layout_warnings"][0]["rule"] == "text-text"
    assert [c["dpi"] for c in warned["checks"]] == [100, 150]
    for check in warned["checks"]:
        assert all(check["objects"][c["a"]]["panel"] == 1 for c in check["contacts"])


def test_independent_repair_ignores_only_the_fixed_pair_at_export(collision):
    scene, fig, first, rate = collision
    first.axes.set_position((.05, .1, .4, .8))
    right = fig.add_axes((.55, .1, .4, .8))
    right.set_axis_off()
    other = SimpleNamespace(axes={"main": right}, axes_meta={"main": {"panel": 1}}, panel=1,
                            spec=SimpleNamespace(names="none"), runs={})
    other.texts = Texts(other)
    scene.panels = other.panels = [scene, other]
    scene.layout_warnings = []
    right.text(.125, .5, "X")
    right.text(360, 225, "X", transform=IdentityTransform())
    readability.check_readability(scene.panels, fig, 150)
    assert fig.dpi == 100
    issue, = scene.layout_warnings
    assert issue["panel"] == 1 and issue["rule"] == "text-text" and "150 dpi" in issue["reason"]
    for d in (100, 150):
        fig.set_dpi(d)
        name, number = [text_box(a, fig.canvas.get_renderer()) for a in (first, rate)]
        assert number.y0 - name.y1 >= 2 * d / 72 - 1e-8
