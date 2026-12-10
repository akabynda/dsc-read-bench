"""Direction words clear steep loop starts; arrows beside curves follow each axes' inversion."""
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.text import Text

from dscgen import PlotFailed, load, make_plot
from dscgen.marks import place_direction_words, start_index
from dscgen.scene import Curve
from dscgen.texts import Texts


def loop_config():
    return (load().only(["return-loop", "cooling", "direction-arrow", "signal-strength", "curve-count",
                         "event-number"])
            .set("base", event="melting", noise="low", units="K_Wg")
            .set("curve-count", count=2).set("event-number", count=2)
            .set("cooling", scope="per curve")
            .set("return-loop", gap=2, shift=0.2, length=0.1, start="open")
            .set("direction-arrow", kind="word", heating="Heating", cooling="Cooling")
            .set("signal-strength", factor=2.5))


def word_box(word):
    fig = word.figure
    if not hasattr(fig.canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    r = fig.canvas.get_renderer()
    word.update_positions(r)
    patch = word.get_bbox_patch()
    if patch is not None:
        word.update_bbox_position_size(r)
        return patch.get_window_extent(r)
    return Text.get_window_extent(word, r)


def drawn_path(line):
    return line.handle.get_transform().transform_path(line.handle.get_path())


def distance_to_path(point, path):
    """Independent Euclidean point-to-segment distance in display pixels, preserving breaks."""
    vertices = path.vertices
    a, b = vertices[:-1], vertices[1:]
    keep = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
    a, b = a[keep], b[keep]
    vector = b - a
    square = np.einsum("ij,ij->i", vector, vector)
    fraction = np.divide(np.einsum("ij,ij->i", point - a, vector), square,
                         out=np.zeros(len(a)), where=square > 0)
    nearest = a + np.clip(fraction, 0, 1)[:, None] * vector
    return float(np.linalg.norm(nearest - point, axis=1).min())


@pytest.mark.parametrize("axes_key,size", [(None, None), ("right-scale", None), ("strips", None), (None, 16)])
def test_seed7_words_clear_both_branches_and_stay_near_their_own_start(axes_key, size, tmp_path):
    cfg = loop_config()
    if axes_key:
        cfg = cfg.set(axes_key, on=True).set("y-sign", on=True)
    if axes_key == "strips":
        cfg = cfg.set("strips", scales="own scales")
    if size:
        cfg = cfg.set("font-size", on=True, size=size).set("text-backing", on=True, density=1)
    scene = make_plot(cfg, 7)
    (tmp_path / f"seed7-{axes_key or 'main'}.png").write_bytes(scene.output)
    lines = [line for c in scene.curves for line in c.lines]
    words = scene.texts.artists("other")
    assert len(words) == len(lines) == 4
    for line in lines:
        (word,) = [a for a in line.direction_marks if a.get_text()]
        assert word.get_text() == {"heating": "Heating", "cooling": "Cooling"}[line.direction]
        assert scene.texts.owner_detail(word) == (line.index, None, line.branch)
        start = start_index(line.x, line.direction)
        assert word.xy == (line.x[start], line.y[start])
        box = word_box(word)
        frame = word.axes.bbox
        assert frame.x0 <= box.x0 < box.x1 <= frame.x1
        assert frame.y0 <= box.y0 < box.y1 <= frame.y1
        for other in lines:
            if np.allclose(other.handle.axes.bbox.bounds, frame.bounds):
                assert not drawn_path(other).intersects_bbox(box.padded(1), filled=False), (
                    axes_key, line.index, line.branch, other.index, other.branch)
        anchor_x = word.axes.transData.transform(word.xy)[0]
        edge = box.x0 if word.get_ha() == "left" else box.x1
        assert abs(edge - anchor_x) <= box.width + 1  # at most one word-width inward
        center = np.array([(box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2])
        own_distance = distance_to_path(center, drawn_path(line))
        for other in scene.curves[line.index].lines:
            if other is not line:
                assert own_distance <= distance_to_path(center, drawn_path(other)) + 1


def test_word_clears_a_steep_segment_without_samples_inside_its_box():
    fig = Figure(figsize=(6, 4), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    ax.set_xlim(-0.5, 10.5)
    ax.set_ylim(-3, 3)
    line = Curve(0, "low", "flat")
    line.x, line.y = np.array([0.0, 3.0, 10.0]), np.array([1.0, -1.0, -1.0])
    line.handle, = ax.plot(line.x, line.y)
    word = ax.annotate("Heating", (0, 1), xytext=(0, -4), textcoords="offset points", ha="left", va="top")
    scene = SimpleNamespace(axes={"main": ax}, line_handles=[line.handle])
    scene.texts = Texts(scene)
    scene.texts.add("other", word, curve=line)
    fig.tight_layout()
    assert drawn_path(line).intersects_bbox(word_box(word), filled=False)
    place_direction_words(scene, fig, [(line, word)])
    assert word.xy == (0, 1)
    assert not drawn_path(line).intersects_bbox(word_box(word).padded(1), filled=False)


def test_a_word_wider_than_its_axes_raises_plotfailed():
    fig = Figure(figsize=(1, 1), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    line = Curve(0, "low", "flat")
    line.x, line.y = np.array([0.0, 1.0]), np.zeros(2)
    line.handle, = ax.plot(line.x, line.y)
    word = ax.annotate("Heating", (0, 0), xytext=(0, 0), textcoords="offset points", fontsize=100)
    scene = SimpleNamespace(axes={"main": ax}, line_handles=[line.handle])
    scene.texts = Texts(scene)
    scene.texts.add("other", word, curve=line)
    assert word_box(word).width > ax.bbox.width
    with pytest.raises(PlotFailed, match="a direction word cannot fit near its line's start"):
        place_direction_words(scene, fig, [(line, word)])


@pytest.mark.parametrize("axes_key", ["right-scale", "strips"])
def test_arrows_beside_are_above_drawn_ink_on_inverted_extra_axes(axes_key):
    cfg = (load().only(["curve-count", axes_key, "y-sign", "direction-arrow"])
           .set("base", event="melting", noise="low", style="report")
           .set("curve-count", count=2).set("direction-arrow", kind="arrow beside"))
    if axes_key == "strips":
        cfg = cfg.set("strips", scales="own scales")
    scene = make_plot(cfg, 7)
    extra = 0
    for line in scene.curves:
        (arrow,) = line.direction_marks
        assert line.handle.axes.yaxis_inverted()
        (hx, hy), (tx, ty) = arrow.xy, arrow.xyann
        under = np.abs(line.x - (hx + tx) / 2) <= abs(hx - tx) / 2 + 1e-9
        assert hy == ty == np.nanmin(line.y[under])
        assert (hx > tx) == (line.direction == "heating")
        extra += line.axes_name != "main"
    assert extra
