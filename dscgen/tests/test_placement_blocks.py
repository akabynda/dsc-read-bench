"""The final block pass keeps corners, anchors, ownership and explicit placements."""
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox

from dscgen import PlotFailed, inspect_geometry, load, readability
from dscgen.placement import SceneLayout
from dscgen.placement_blocks import _empty, place_blocks
from dscgen.texts import Texts, text_in_corner


@pytest.fixture
def panel():
    fig = Figure(figsize=(4.005, 3.005), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((.1, .1, .8, .8))
    ax.set(xticks=[], yticks=[], xlim=(0, 1), ylim=(0, 1))
    scene = SimpleNamespace(axes={"main": ax}, axes_meta={"main": {"panel": 0}}, panel=0, layout={},
                            spec=SimpleNamespace(corners_taken=set()), runs={})
    scene.texts = Texts(scene)
    yield scene, fig, ax
    fig.clear()


def _ink(fig, artists):
    renderer = RendererAgg(*fig.bbox.size, fig.dpi)
    for artist in artists:
        artist.draw(renderer)
    return np.asarray(renderer.buffer_rgba())[:, :, 3] > 0


def test_search_rejects_overhangs_at_every_canvas_edge():
    layer = np.zeros((4, 5), dtype=bool)
    layer[1, 2] = True
    fields = [Bbox.from_extents(-.2, 0, .8, 1), Bbox.from_extents(0, .5, 1.1, 2)]
    dx, dy = np.arange(6), np.arange(-1, 4)
    free = np.ones((len(dy), len(dx)), dtype=bool)
    _empty(layer, fields, dx, dy, free)
    expected = np.zeros_like(free)
    for row, y in enumerate(dy):
        for col, x in enumerate(dx):
            if 1 <= x <= 3 and 0 <= y <= 2:
                expected[row, col] = not (layer[y, x-1:x+1].any() or layer[y:y+2, x:x+2].any())
    np.testing.assert_array_equal(free, expected)


@pytest.mark.parametrize("reject", [False, True])
def test_framed_stack_moves_or_rolls_back_as_one(panel, monkeypatch, reject):
    scene, fig, ax = panel
    cells = [text_in_corner(scene, text, "upper left", curve=i) for i, text in enumerate(["Onset", "Peak"])]
    scene.texts.corner_block([[a] for a in cells])
    rect = Bbox.union([a.get_window_extent(fig.canvas.get_renderer()) for a in cells]).padded(3)
    box = rect.transformed(fig.transFigure.inverted())
    frame = Rectangle(box.p0, *box.size, transform=fig.transFigure, fill=False)
    ax.add_artist(frame)
    scene.texts.corner_frame(cells[0], frame)
    y = ax.transAxes.inverted().transform(rect.p1)[1] - .04
    line = ax.axhline(y)
    assert (_ink(fig, cells) & _ink(fig, [line])).any()
    before = np.array([a.xyann for a in cells])
    anchors = [a.xy for a in cells]
    layout = SceneLayout([scene], fig, 137)
    rejected = []
    if reject:
        check = readability._check

        def verify(scenes, fig, moved):
            if fig.dpi == 137 and np.any(cells[0].xyann != before[0]):
                rejected.append(cells[0].xyann)
                raise PlotFailed("export collision")
            return check(scenes, fig, moved)

        monkeypatch.setattr(readability, "_check", verify)
    place_blocks(layout)
    assert fig.dpi == 100
    assert [a.xy for a in cells] == anchors
    assert [scene.texts.owner(a) for a in cells] == [(0, None), (1, None)]
    shift = np.array([a.xyann for a in cells]) - before
    np.testing.assert_allclose(shift[0], shift[1])
    np.testing.assert_allclose(shift[0], (frame.get_xy() - box.p0) * fig.get_size_inches() * 72, atol=1e-10)
    if reject:
        assert rejected and not shift.any()
        return
    assert shift[0, 1] < 0
    for dpi in layout.densities:
        with layout.at(dpi) as renderer:
            assert not (_ink(fig, cells) & _ink(fig, [line])).any()
            block = frame.get_window_extent(renderer)
            x, y = ax.transAxes.inverted().transform((block.p0 + block.p1) / 2)
            assert 0 < x < .5 < y < 1
            for a in cells:
                assert all(block.contains(*p) for p in a.get_window_extent(renderer).get_points())


@pytest.mark.parametrize("place", [None, "skipped", "inside", "outside right", "below"])
def test_only_auto_moves_legends(panel, place):
    scene, fig, ax = panel
    ax.axhline(.9, label="sample")
    key = ax.legend(loc="upper left")
    if place:
        scene.runs["legend-place"] = SimpleNamespace(applied=place != "skipped", values={"place": [place]})
    assert key.get_window_extent().contains(*ax.transData.transform((.1, .9)))
    original = key.get_bbox_to_anchor()
    place_blocks(SceneLayout([scene], fig, 150))
    assert key.get_bbox_to_anchor() is original


def test_auto_and_panel_letter_avoid_strips_at_both_resolutions():
    cfg = (load().only(["curve-count", "x-margin", "name-place", "name-text", "legend-place", "panel-letter",
                        "strips"])
           .set("curve-count", count=5).set("x-margin", margin=.02).set("name-place", place="legend")
           .set("name-text", kind="substance").set("legend-place", place="auto")
           .set("panel-letter", place="inside upper left", form="(a)"))
    result = inspect_geometry(cfg, 5)
    assert result["status"] == "ok"
    assert {m["kind"] for m in result["adjustments"]} >= {"corner", "legend"}
    assert len(result["checks"]) == 2
    for check in result["checks"]:
        assert not check["contacts"]
