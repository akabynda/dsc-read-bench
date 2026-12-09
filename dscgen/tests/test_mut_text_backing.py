"""Item 106, text-backing."""
import io

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgb
from PIL import Image

from dscgen import MUTATORS, ConfigError, load, make_plot
from dscgen.draw import fraction_to_pixels
from dscgen.mutator import Mutator

from .helpers import with_test_mutators

MUT = "text-backing"


def renderer_of(artist):
    """A renderer for an artist of a closed figure (pyplot leaves it a canvas that cannot draw)."""
    fig = artist.figure
    if not hasattr(fig.canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    return fig.canvas.get_renderer()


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
            dx, dy = m.rng.uniform(-30, 30, 2)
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


def test_limits():
    for bad in ([-0.1, 0.5], [0.2, 1.1], [0.8, 0.2]):
        with pytest.raises(ConfigError):
            load().set(MUT, density=bad)
