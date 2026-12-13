"""Zoom and inset geometry on the actual source axes at export resolution."""
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
from matplotlib.text import Text

from dscgen import MUTATORS, PlotFailed, load, make_plot
from dscgen.labels import columns, rows
from dscgen.mutators.inset import CORNERS
from dscgen.mutators.zoom_fragment import max_factor
from dscgen.texts import text_box
from dscgen.zooms import drawn_grid, taken

ZOOM = "zoom-fragment"


def settings(*keys):
    return load().only(["curve-count", "event-number", *keys]).set("curve-count", count=2).set("event-number", count=2)


def export(scene):
    fig = scene.curves[0].handle.axes.figure
    FigureCanvasAgg(fig)
    fig.set_dpi(scene.spec.dpi)
    fig.canvas.draw()
    return fig.axes[0], fig.canvas.get_renderer()


@pytest.mark.parametrize("seed", [5, 15])
def test_zoom_uses_the_source_strip_and_rejects_an_impossible_fixed_scale(seed):
    cfg = settings("strips", ZOOM)
    scene = make_plot(cfg.set("strips", scales="own scales"), seed)
    values = scene.runs[ZOOM].values
    curve, branch, _ = values["event"][0]
    line = scene.curves[curve].lines[branch]
    source = line.handle.axes
    fragment, = source.child_axes
    points = fragment.lines[0].get_xydata()
    original, copy = source.transData.transform(points), fragment.transData.transform(points)
    np.testing.assert_allclose(original[:, 0], copy[:, 0])
    assert np.ptp(copy[:, 1]) / np.ptp(original[:, 1]) == pytest.approx(values["magnification"][0])
    assert source.bbox.y0 < fragment.bbox.y0 < fragment.bbox.y1 < source.bbox.y1
    assert fragment.bbox.y0 > original[:, 1].max() or fragment.bbox.y1 < original[:, 1].min()
    assert scene.runs["strips"].values["y_limits"][0][line.axes_name] == list(source.get_ylim())
    with pytest.raises(PlotFailed, match="fixed one scale.*no room"):
        make_plot(cfg.set("strips", scales="one scale").set(ZOOM, magnification=2), seed)


@pytest.mark.parametrize("key", ["inset", "inset-other"])
def test_strip_inset_scores_the_data_and_keeps_the_rows(key):
    cfg = settings("strips", key).set("curve-count", count=4).set("event-number", count=[0, 8])
    scene = make_plot(cfg, 400003904)
    main, _ = export(scene)
    values = scene.runs[key].values
    assert len(rows(scene, "plot.png", columns(MUTATORS))) == 14
    assert values["corner"] == ["lower right"]
    # Reconstruct the scene excluding the newly placed inset after render has closed the axes registry.
    scene.axes = {"main": main, **{c.axes_name: c.handle.axes for c in scene.curves}}
    grid = drawn_grid(scene, main.figure, main)
    scores = [taken(grid, place) for place in values["places"][0]]
    assert 0 < grid.sum() < grid.size
    assert scores == values["drawn_cells"][0]
    assert scores[CORNERS.index(values["corner"][0])] == min(scores)


def test_fixed_scale_draws_only_feasible_values_and_keeps_fixed_magnification():
    cfg = settings("strips", ZOOM).set("strips", scales="one scale").set(ZOOM, length=[1.1, 20])
    scene = make_plot(cfg.set(ZOOM, magnification=[1.01, 100]), 0)
    values = scene.runs[ZOOM].values
    lo, hi = values["magnification_range"][0]
    assert 0 < values["eligible_events"][0] < 4
    assert lo == 1.01 and lo <= values["magnification"][0] <= hi < 100
    assert make_plot(cfg.set(ZOOM, magnification=1.01), 0).runs[ZOOM].values["magnification"] == [1.01]


def test_clipped_and_discontinuous_samples_keep_a_monotone_magnification_bound():
    line = SimpleNamespace(T=np.arange(6), y=np.array([0, 0, np.nan, 1, 2, 4]))
    event = SimpleNamespace(center=0, p={"width_K": 2})
    caps = [max_factor(line, event, r, (0, 10)) for r in (1.5, 2, 3, 4, 5, 10)]
    assert caps[:2] == [np.inf, np.inf]
    assert caps[2:] == pytest.approx([7.9 / 1.2, 6.9 / 2.4, 4.9 / 4.8, 4.9 / 4.8])


def test_fixed_right_strip_is_excluded_before_the_draw_when_it_cannot_fit():
    cfg = (settings("strips", "right-scale", ZOOM).set("strips", scales="own scales")
           .set("right-scale", count=1, share=1).set(ZOOM, magnification=100))
    scene = make_plot(cfg, 5)
    values = scene.runs[ZOOM].values
    right, = scene.runs["right-scale"].values["strip_axes"][0]
    assert values["constraints"] == [{right: "fixed right scale"}]
    assert scene.curves[values["event"][0][0]].axes_name != right
    assert values["magnification"] == [100]


@pytest.mark.parametrize("key", ["event-temperature", "event-heat", "event-word", "event-letter"])
@pytest.mark.parametrize("seed", [5, 15])
def test_fragment_arrow_avoids_event_labels(seed, key):
    scene = make_plot(settings(ZOOM, key), seed)
    main, renderer = export(scene)
    arrow, = (t.arrow_patch for t in main.texts if getattr(t, "arrow_patch", None) is not None)
    path = arrow.get_path().transformed(arrow.get_transform())
    assert not any(path.intersects_bbox(text_box(a, renderer), filled=False)
                   for a in scene.texts.artists("event texts"))


@pytest.mark.parametrize("keys", [(), ("tick-start",), ("tick-step", "tick-start")])
@pytest.mark.parametrize("seed", [5, 15])
def test_inset_keeps_each_tick_clear_of_other_numbers_and_curves(seed, keys):
    scene = make_plot(settings("inset", *keys), seed)
    main, renderer = export(scene)
    inset, = main.child_axes
    numbers = [a for axis in (inset.xaxis, inset.yaxis) for t in axis.get_major_ticks()
               if min(axis.get_view_interval()) <= t.get_loc() <= max(axis.get_view_interval())
               for a in (t.label1, t.label2) if a.get_visible() and a.get_text()]
    if seed == 5 and keys == ("tick-start",):
        assert [a.get_text() for a in numbers[:8]] == [f"{240.625 + 2.5 * i:g}" for i in range(8)]
    boxes = [text_box(a, renderer) for a in numbers]
    assert not any(a.overlaps(b) for a, b in combinations(boxes, 2))
    assert not any(h.get_path().transformed(h.get_transform()).intersects_bbox(b, filled=False)
                   for h in scene.line_handles for b in boxes)


def assert_inset_ink_separate(scene, check_name=False):
    """Draw the visible labels and the original plotted lines in independent layers at both resolutions."""
    fig = scene.curves[0].handle.axes.figure
    FigureCanvasAgg(fig)
    inset, = [ax for ax in fig.axes[0].child_axes if ax.axison]
    for dpi in (fig.dpi, scene.spec.dpi):
        fig.set_dpi(dpi)
        fig.canvas.draw()
        renderer = RendererAgg(*map(int, fig.bbox.size), dpi)
        numbers = [a for axis in (inset.xaxis, inset.yaxis) for t in axis.get_major_ticks()
                   if t.get_visible() and min(axis.get_view_interval()) <= t.get_loc() <= max(axis.get_view_interval())
                   for a in (t.label1, t.label2) if a.get_visible() and a.get_text()]
        assert numbers
        for label in [*numbers, inset.xaxis.label, inset.yaxis.label]:
            label.draw(renderer)
        ink = np.asarray(renderer.buffer_rgba())[:, :, 3].copy() > 0
        renderer.clear()
        for handle in scene.line_handles:
            handle.draw(renderer)
        assert not np.any(ink & (np.asarray(renderer.buffer_rgba())[:, :, 3] > 0))
        if check_name:
            assert "130" in {a.get_text() for a in numbers}
            names = scene.texts.artists("curve names")
            assert "sucrose, Tc = 419.3 K" in {a.get_text() for a in names}
            renderer.clear()
            for name in names:
                Text.draw(name, renderer)
            assert not np.any(ink & (np.asarray(renderer.buffer_rgba())[:, :, 3] > 0))


def test_inset_numbers_clear_thick_strokes_and_markers_without_changing_a_fixed_size():
    cfg = (settings("inset", "markers", "curve-thickness").set("inset", size=0.32)
           .set("markers", size=8, count=20).set("curve-thickness", width=3))
    scene = make_plot(cfg, 5)
    assert scene.runs["inset"].values["size"] == [0.32]
    assert_inset_ink_separate(scene)


def test_other_inset_repositions_the_number_130_off_the_sucrose_label():
    keys = ("peak-width noise-grain record-step calculated-curve right-scale minor-ticks axis-line-place "
            "exo-visible exo-side curve-spacing name-place name-text name-results name-color neighbour "
            "zoom-panel footer inset-other region-mark zoom-fragment grid-lines font-weight jpeg two-color").split()
    cfg = settings(*keys).set("curve-count", count=7).set("event-number", count=[0, 8])
    scene = make_plot(cfg, 400006368)
    data = scene.runs["inset-other"].values
    assert 0.25 <= data["size"][0] <= 0.4
    assert data["drawn_cells"][0][CORNERS.index(data["corner"][0])] == min(data["drawn_cells"][0])
    assert_inset_ink_separate(scene, check_name=True)
