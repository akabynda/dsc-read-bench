"""Item 74, text-backing."""
import io
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgb, to_rgba
from matplotlib.figure import Figure
from PIL import Image

from dscgen import MUTATORS, ConfigError, load, make_plot
from dscgen.draw import fraction_to_pixels
from dscgen.mutator import Mutator
from dscgen.mutators.text_backing import back
from dscgen.texts import Texts

from .helpers import with_test_mutators

MUT = "text-backing"


def renderer_of(artist):
    """A renderer for an artist of a closed figure (pyplot leaves it a canvas that cannot draw)."""
    fig = artist.figure
    if not hasattr(fig.canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    return fig.canvas.get_renderer()


@pytest.mark.parametrize("seed,edge", [(5, "#808080"), (9, "none")])
@pytest.mark.parametrize("density", [0, None, 1])
def test_legend_backing_keeps_the_chosen_edge(seed, edge, density):
    cfg = load().only(["curve-count", "legend-frame", MUT]).set("curve-count", count=[2, 2])
    if density is not None:
        cfg = cfg.set(MUT, density=[density, density])
    s = make_plot(cfg, seed)
    if density is None:
        (density,) = s.runs[MUT].values["density"]
        assert 0 < density < 1
    patch = s.curves[0].handle.axes.get_legend().get_frame()
    assert patch.get_visible()
    assert patch.get_facecolor() == (1, 1, 1, density)
    assert patch.get_edgecolor() == to_rgba(edge)
    if edge == "none":
        bare = make_plot(cfg.set(MUT, on=False), seed)
        assert not bare.curves[0].handle.axes.get_legend().get_frame().get_visible()
        # A curve crosses the legend on this seed.
        assert (s.output == bare.output) == (density == 0)


def test_white_boxes_under_the_legend_and_the_texts_inside_only():
    with with_test_mutators() as cfg:
        cfg = (cfg.only([MUT, "test-texts", "test-exo", "test-curves"]).set(MUT, density=[0.3, 0.3])
               .set("test-exo", variant=["under"]).set("test-curves", k=[2, 3]))
        legends = 0
        for seed in range(10):  # their places after the final layout decide (Annotation extents are updated)
            s = make_plot(cfg, seed)
            ax = s.texts.artists("event texts")[0].axes
            legend = ax.get_legend()
            legend_texts = legend.get_texts() if legend is not None else []
            placed = (s.texts.artists("corner texts") + s.texts.artists("event texts")
                      + [t for t in s.texts.artists("curve names") if t not in legend_texts])
            r, frame = renderer_of(ax), ax.get_window_extent(renderer_of(ax))
            centre = [(b.x0 + b.x1) / 2 for b in (t.get_window_extent(r) for t in placed)], \
                     [(b.y0 + b.y1) / 2 for b in (t.get_window_extent(r) for t in placed)]
            inside = [t for t, x, y in zip(placed, *centre) if frame.x0 <= x <= frame.x1 and frame.y0 <= y <= frame.y1]
            assert len(inside) >= 4  # test-texts makes no room: a text beside a top may stand out of the frame
            for t in inside:
                patch = t.get_bbox_patch()
                assert patch is not None and patch.get_facecolor() == pytest.approx((1, 1, 1, 0.3))
                assert patch.get_edgecolor()[3] == 0
            outside = (s.texts.artists("other") + s.texts.artists("axis labels") + s.texts.artists("title")
                       + [t for t in s.texts.artists("tick numbers") if t.get_text()] + list(legend_texts)
                       + [t for t in placed if t not in inside])
            assert s.texts.artists("other")[0].get_text().startswith("exo")  # the note under the x axis
            assert all(t.get_bbox_patch() is None for t in outside)
            if legend is not None:
                legends += 1
                assert legend.get_frame().get_facecolor() == pytest.approx((1, 1, 1, 0.3))
                assert legend.get_frame().get_alpha() == 0.3
        assert legends


def _free_text(scene, m):
    """A text drawn in the middle of the axes and not registered."""
    def put(scene, fig, axes):
        scene.info["free"] = axes["main"].text(0.5, 0.5, "free", transform=axes["main"].transAxes)
    scene.on("draw_curves", put)


FREE = Mutator(9305, "test-free-text", "draw", {}, _free_text)


def test_only_registered_texts_get_a_box():
    cfg = load().only([MUT]).set(MUT, density=[1, 1])
    MUTATORS[FREE.key] = FREE
    try:
        cfg = cfg.update({"mutators": {FREE.key: {"on": True, "p": 1}}})
        for seed in range(2):
            assert make_plot(cfg, seed).info["free"].get_bbox_patch() is None
    finally:
        MUTATORS.pop(FREE.key)


def _edge_texts(scene, m):
    """Registered texts at the corners of the drawn data, each moved a random number of points, placed before the
    layout: the layout moves the frame and the points under them, so whether each is inside changes."""
    def put(scene, fig, axes):
        ax, c = axes["main"], scene.curves[0]
        corners = [(x, y) for x in (c.x.min(), c.x.max()) for y in (np.nanmin(c.y), np.nanmax(c.y))]
        for k in range(48):
            # Jitter a 4 by 3 grid at each corner. Straddle the top edge and leave room for the tick labels.
            dx, dy = m.rng.uniform(-2, 2, 2)
            dx += (1 if k % 4 < 2 else -1) * (k // 4 % 4) * 16
            dy += (24 if k % 2 else 32) - (k // 16) * 16
            scene.texts.add("other", ax.annotate("x", xy=corners[k % 4], xytext=(dx, dy), textcoords="offset points",
                                                 ha="center", va="center", annotation_clip=False))
    scene.on("draw_curves", put)


EDGE = Mutator(9306, "test-edge-texts", "draw", {}, _edge_texts)


def test_texts_at_their_places_after_the_layout():
    """A text gets a box exactly when its centre lies inside the frame where the layout left it."""
    cfg = load().only([MUT]).set(MUT, density=[0.5, 0.5])
    MUTATORS[EDGE.key] = EDGE
    try:
        cfg = cfg.update({"mutators": {EDGE.key: {"on": True, "p": 1}}})
        boxed = 0
        for seed in range(4):
            s = make_plot(cfg, seed)
            texts = s.texts.artists("other")
            assert len(texts) == 48
            r = renderer_of(texts[0])
            frame = texts[0].axes.get_window_extent(r)
            for t in texts:
                b = t.get_window_extent(r)
                x, y = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2
                assert (t.get_bbox_patch() is not None) == (frame.x0 <= x <= frame.x1 and frame.y0 <= y <= frame.y1)
                boxed += t.get_bbox_patch() is not None
        assert 0 < boxed < 4 * 48
    finally:
        MUTATORS.pop(EDGE.key)


def curve_pixels_under_cover(s, tolerance=40):
    """Pixels of curve 0's colour inside the box of the text over its first event (test-cover)."""
    (cover,) = s.texts.artists("other")
    fig = cover.figure
    box = cover.get_window_extent(renderer_of(cover))
    frac = fig.transFigure.inverted().transform(box.get_points())
    (x0, y1), (x1, y0) = fraction_to_pixels(frac, fig, s.spec.dpi, s.image.size)
    a = np.asarray(Image.open(io.BytesIO(s.output)).convert("RGB"), int)
    inner = a[int(y0) + 1:int(y1) - 1, int(x0) + 1:int(x1) - 1]
    rgb = np.array(to_rgb(s.curves[0].color)) * 255
    return int((np.abs(inner - rgb).max(axis=2) <= tolerance).sum())


def test_an_opaque_box_hides_the_curve_and_a_clear_one_does_not():
    with with_test_mutators() as cfg:
        cfg = cfg.only([MUT, "test-cover"]).set("base", style="plain", noise="low")
        for seed in range(4):
            assert curve_pixels_under_cover(make_plot(cfg.set(MUT, density=[1, 1]), seed)) == 0
            assert curve_pixels_under_cover(make_plot(cfg.set(MUT, density=[0, 0]), seed)) > 20


def test_densities_are_drawn_from_the_interval_and_shared_by_panels():
    values = [make_plot(load().only([MUT]).set(MUT, density=[0.2, 0.6]), seed).runs[MUT].values["density"][0]
              for seed in range(10)]
    assert all(0.2 <= v <= 0.6 for v in values) and len(set(values)) == 10
    with with_test_mutators() as cfg:
        cfg = cfg.only([MUT, "test-panels", "test-texts"])
        for seed in range(2):
            s = make_plot(cfg, seed)
            assert len(s.panels) == 4
            densities = {p.runs[MUT].values["density"][0] for p in s.panels}
            alphas = {t.get_bbox_patch().get_facecolor()[3] for p in s.panels for t in p.texts.artists("corner texts")}
            assert len(densities) == 1 and len(alphas) == 1 and alphas.pop() == pytest.approx(densities.pop())


def test_production_panels_use_final_axis_label_positions():
    cfg = (load().only([MUT, "panels"]).set("base", style="plain", noise="low")
           .set(MUT, density=[0.2, 0.6]).set("panels", rows=[1, 1], cols=[2, 2]))
    s = make_plot(cfg, 1060004)
    assert len(s.panels) == 2
    for panel in s.panels:
        ax = panel.curves[0].handle.axes
        renderer = renderer_of(ax)
        ax.figure.canvas.draw()  # savefig restores the figure DPI; refresh display-coordinate labels at this DPI
        frame = ax.get_window_extent(renderer)
        for label in (ax.xaxis.label, ax.yaxis.label):
            box = label.get_window_extent(renderer)
            assert not frame.contains((box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2)
            assert label.get_bbox_patch() is None


@pytest.mark.parametrize("side", ["left", "right"])
def test_backing_refreshes_axis_positions_without_changing_layout(side):
    fig = Figure(figsize=(6, 4))
    FigureCanvasAgg(fig)
    old_x, new_x = (0.45, 0.15) if side == "left" else (0.15, 0.45)
    ax = fig.add_axes([old_x, 0.2, 0.4, 0.6])
    ax.set_ylabel("External label")
    ax.yaxis.set_label_position(side)
    ax.yaxis.tick_left() if side == "left" else ax.yaxis.tick_right()
    fig.canvas.draw()
    ax.set_position([new_x, 0.2, 0.4, 0.6])
    scene = SimpleNamespace(axes={"main": ax})
    scene.texts = Texts(scene)
    internal = scene.texts.add("other", ax.text(0.5, 0.5, "Inside", transform=ax.transAxes))
    free = ax.text(0.5, 0.7, "Unregistered", transform=ax.transAxes)
    renderer = fig.canvas.get_renderer()
    stale = ax.yaxis.label.get_window_extent(renderer)
    assert ax.bbox.contains((stale.x0 + stale.x1) / 2, (stale.y0 + stale.y1) / 2)
    position, limits = ax.get_position().bounds, (ax.get_xlim(), ax.get_ylim())
    back(scene, fig, 0.4)
    assert ax.yaxis.label.get_bbox_patch() is None
    assert internal.get_bbox_patch().get_facecolor() == pytest.approx((1, 1, 1, 0.4))
    assert free.get_bbox_patch() is None
    assert ax.get_position().bounds == position and (ax.get_xlim(), ax.get_ylim()) == limits
    final = ax.yaxis.label.get_position()
    fig.canvas.draw()
    assert ax.yaxis.label.get_position() == final
    ax.yaxis.set_label_coords(0.25, 0.5)
    back(scene, fig, 0.4)
    assert ax.yaxis.label.get_bbox_patch().get_facecolor() == pytest.approx((1, 1, 1, 0.4))


def test_limits():
    for bad in ([-0.1, 0.5], [0.2, 1.1], [0.8, 0.2]):
        with pytest.raises(ConfigError):
            load().set(MUT, density=bad)
