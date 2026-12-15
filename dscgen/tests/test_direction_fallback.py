"""Direction marks in a warned drawing must still be readable at both resolutions."""
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
from matplotlib.figure import Figure

from dscgen import PlotFailed, direction_layout, inspect_geometry, load, make_plot
from dscgen.marks import mark_direction, register_direction_mark
from dscgen.scene import Curve
from dscgen.texts import Texts, text_box

from .test_direction_clearance import distance_to_path, drawn_path


def _panel(direction="heating", item=84, inverted=False):
    fig = Figure(figsize=(5, 3), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    ax.set_xlim((7, 3) if inverted else (3, 7))
    ax.set_ylim(0, 1)
    first = SimpleNamespace(spec=SimpleNamespace(dpi=150), layout_warnings=None)
    scene = SimpleNamespace(axes={"main": ax}, line_handles=[], panel=1)
    scene.panels = [first, scene]
    scene.texts = Texts(scene)
    words = []
    for i in range(2):
        line = Curve(i, "low", "flat", direction=direction)
        # Neither end of the visible segment is inside the frame. Ignore both disconnected tails.
        line.x = np.array([-20., -19., -18., 0., 10., 28., 29., 30.])
        line.y = line.y_clean = np.array([.1, .1, np.nan, .5, .5, np.nan, .9, .9])
        line.handle, = ax.plot(line.x, line.y)
        scene.line_handles.append(line.handle)
        if item == 27:
            word = mark_direction(ax, line.x, line.y, direction)
        else:
            j = 0 if direction == "heating" else -1
            word = ax.annotate(direction, (line.x[j], line.y[j]), xytext=(0, 0), textcoords="offset points")
        word.set_bbox(dict(facecolor="white", edgecolor="black", pad=2))
        words.append((line, register_direction_mark(scene, line, word)))
    return scene, fig, words


@pytest.mark.parametrize("item,direction,inverted", [(27, "cooling", False), (28, "heating", True),
                                                      (84, "heating", False), (84, "cooling", True)])
def test_clipped_starts_use_separate_rows_at_the_visible_end(item, direction, inverted):
    scene, fig, words = _panel(direction, item, inverted)
    first = scene.panels[0]
    args = dict(gap_pt={27: 6, 28: 3, 84: 4}[item], slides=[0] if item == 28 else None, arrow=item == 84)
    with pytest.raises(PlotFailed, match="direction word") as original:
        direction_layout.fit_words(scene, fig, words, **args)
    first.layout_warnings = []
    direction_layout.fit_words(scene, fig, words, **args)
    assert first.layout_warnings == [dict(panel=1, code="direction-fit", reason=str(original.value))]
    assert fig.dpi == 100
    for dpi in (100, 150):
        fig.set_dpi(dpi)
        renderer = RendererAgg(*fig.bbox.size, dpi)
        boxes = []
        for line, word in words:
            assert word.get_visible() and word.get_text() == direction
            assert scene.texts.owner_detail(word) == (line.index, None, 0)
            assert (word.get_position() if item == 27 else word.xy) == (
                (-20, .1) if direction == "heating" else (30, .9))
            renderer.clear()
            word.draw(renderer)
            assert np.any(np.asarray(renderer.buffer_rgba())[:, :, 3])
            box, frame = text_box(word, renderer), word.axes.bbox
            assert all(frame.contains(*xy) for xy in box.get_points())
            left = (direction == "heating") != inverted
            assert (box.x0 - frame.x0 if left else frame.x1 - box.x1) < box.width / 2
            assert abs(box.intervaly.mean() - frame.intervaly.mean()) < 2 * box.height
            assert not line.handle.get_path().transformed(line.handle.get_transform()).intersects_bbox(box, False)
            boxes.append(box)
        assert boxes[0].y1 < boxes[1].y0 or boxes[1].y1 < boxes[0].y0


def test_same_colour_loop_prefers_its_own_branch_past_an_obstruction():
    scene, fig, words = _panel()
    scene.panels[0].layout_warnings = []
    (one, heating), (two, cooling) = words
    two.direction = "cooling"
    cooling.set_text("cooling")
    cooling.xy = (two.x[-1], two.y[-1])
    two.y[3:5] = .525
    two.handle.set_ydata(two.y)
    two.handle.set_color(one.handle.get_color())
    two.parent = one
    one.branches.append(two)
    ax = heating.axes
    obstacle = ax.text(3.92, .426, "MMMMMMMMMM", va="center", ha="center", fontsize=13)
    scene.texts.add("other", obstacle, 0)
    direction_layout.fit_words(scene, fig, words, gap_pt=3, slides=[0])
    assert scene.panels[0].layout_warnings[0]["code"] == "direction-fit"
    for dpi in (100, 150):
        fig.set_dpi(dpi)
        renderer = fig.canvas.get_renderer()
        lower = text_box(heating, renderer)
        upper = text_box(cooling, renderer)
        assert lower.y1 < ax.transData.transform((3, .5))[1]
        assert upper.y0 > ax.transData.transform((7, .525))[1]
        assert not lower.overlaps(text_box(obstacle, renderer))
        assert not upper.overlaps(text_box(obstacle, renderer))


def test_undrawable_word_still_rejects_the_figure():
    scene, fig, words = _panel()
    scene.panels[0].layout_warnings = []
    words[1][1].set_fontsize(200)
    with pytest.raises(PlotFailed, match="cannot draw heating direction word for curve 1"):
        direction_layout.fit_words(scene, fig, words, 4, arrow=True)
    assert all(w.xyann == (0, 0) for _, w in words)


def test_unrelated_plot_failure_is_not_reclassified(monkeypatch):
    scene, fig, words = _panel()
    scene.panels[0].layout_warnings = []

    def fail(*args):
        raise PlotFailed("fatal")

    monkeypatch.setattr(direction_layout, "_options", fail)
    with pytest.raises(PlotFailed, match="fatal"):
        direction_layout.fit_words(scene, fig, words, 4, arrow=True)
    assert not scene.panels[0].layout_warnings


def test_two_scales_keep_both_direction_words_and_strict_rejects_the_same_reason():
    settings = {k: {} for k in ("markers", "curve-dash", "decimal-sign", "event-word", "axis-thickness",
                                 "right-scale", "vertical-line", "event-letter", "event-arrow", "direction-arrow")}
    settings.update({"curve-count": {"count": 2}, "event-number": {"count": 1}})
    cfg = load().only(settings).update({"mutators": settings})
    report = inspect_geometry(cfg, 1705819047, strict=False)
    assert report["plot_failure"] is None
    first = report["layout_warnings"][0]
    assert first["code"] == "direction-fit" and first["panel"] == 0
    assert [c["dpi"] for c in report["checks"]] == [100, 150]
    for check in report["checks"]:
        words = [o for o in check["objects"] if o["kind"] == "text" and "direction-arrow" in o["keys"]]
        assert sorted((o["curve"], o["label"]) for o in words) == [(0, "heating"), (1, "heating")]
        ids = {w["id"] for w in words}
        assert not any(h["a"] in ids or h["b"] in ids for h in check["contacts"])
    strict = inspect_geometry(cfg, 1705819047, strict=True)
    assert strict["plot_failure"] == first["reason"]
    scene = make_plot(cfg, 1705819047, strict=False)
    fig = scene.curves[0].handle.figure
    FigureCanvasAgg(fig)
    for dpi in (100, 150):
        fig.set_dpi(dpi)
        for line, other in zip(scene.curves, reversed(scene.curves)):
            word, = [a for a in line.direction_marks if a.get_text()]
            center = text_box(word, fig.canvas.get_renderer()).get_points().mean(axis=0)
            assert distance_to_path(center, drawn_path(line)) < distance_to_path(center, drawn_path(other))
