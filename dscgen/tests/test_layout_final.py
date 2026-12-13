"""Artists tied to labels follow their final spacing before canvas fitting."""
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_hex
from matplotlib.figure import Figure

from dscgen import load, make_plot


@pytest.mark.parametrize("distance", [None, 4, 60])
@pytest.mark.parametrize("panels", [1, 2])
@pytest.mark.parametrize("panel_letter", [False, True])
def test_below_legend_stays_below_the_final_axis_label(monkeypatch, distance, panels, panel_letter):
    original = Figure.savefig
    found = []

    def save(fig, *args, **kwargs):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax in fig.axes:
            legend = ax.get_legend()
            if legend is None:
                continue
            axis_box = ax.xaxis.get_tightbbox(renderer)
            box = legend.get_window_extent(renderer)
            gap = (axis_box.y0 - box.y1) * 72 / fig.dpi
            assert gap >= 2 - 0.1
            assert box.y0 >= 0 and box.x0 >= 0 and box.x1 <= fig.bbox.x1
            if panel_letter:
                letters = [t for t in ax.texts if t.get_visible() and 0 < len(t.get_text()) <= 3]
                assert len(letters) == 1
                assert letters[0].get_window_extent(renderer).y0 >= box.y1 + 1
            found.append(gap)
        return original(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", save)
    cfg = (load().only(["name-place", "legend-place", "title-distance", "curve-count"])
           .set("name-place", place="legend").set("legend-place", place="below")
           .set("curve-count", count=3))
    cfg = cfg.set("title-distance", on=False) if distance is None else cfg.set("title-distance", distance=distance)
    if panels > 1:
        cfg = cfg.set("panels", on=True, rows=1, cols=panels)
    if panel_letter:
        cfg = cfg.set("panel-letter", on=True, place="under the plot")
    scene = make_plot(cfg, 4)
    width, height = scene.spec.figsize
    assert scene.image.size == (int(width * panels * scene.spec.dpi), int(height * scene.spec.dpi))
    assert len(found) == panels
    assert all("draw_layout" in panel._closed for panel in scene.panels)


@pytest.mark.parametrize("distance", [None, 30])
def test_external_legend_clears_both_right_scales_at_output_dpi(distance):
    cfg = (load().only(["curve-count", "legend-place", "right-scale", "second-quantity"])
           .set("curve-count", count=2).set("legend-place", place="outside right"))
    if distance is not None:
        cfg = cfg.set("title-distance", on=True, distance=distance)
    scene = make_plot(cfg, 5)
    fig = scene.curves[0].handle.figure
    fig.set_dpi(scene.spec.dpi)
    FigureCanvasAgg(fig).draw()
    renderer = fig.canvas.get_renderer()
    main, right, mass = fig.axes
    box = mass.get_legend().get_window_extent(renderer)
    assert all(ax.yaxis.get_tightbbox(renderer).x1 < box.x0 for ax in (right, mass))
    assert fig.bbox.contains(*box.p0) and fig.bbox.contains(*box.p1)
    assert main.bbox.bounds == right.bbox.bounds == mass.bbox.bounds
    assert tuple(fig.get_size_inches()) == scene.spec.figsize


def test_below_legend_uses_the_width_of_each_panel_at_output_dpi():
    cfg = (load().only(["curve-count", "name-place", "legend-place", "title-distance"])
           .set("curve-count", count=12).set("name-place", place="legend")
           .set("legend-place", place="below").set("title-distance", distance=60)
           .set("panels", on=True, rows=1, cols=2)
           .set("panel-letter", on=True, place="under the plot")
           .set("name-results", on=True, number=["heat"], decimals=2))
    scene = make_plot(cfg, 5)
    fig = scene.curves[0].handle.figure
    fig.set_dpi(scene.spec.dpi)
    FigureCanvasAgg(fig).draw()
    renderer = fig.canvas.get_renderer()
    width, height = scene.spec.figsize
    assert scene.image.size == (int(2 * width * scene.spec.dpi), int(height * scene.spec.dpi))
    assert len(fig.axes) == 2
    for i, ax in enumerate(fig.axes):
        legend = ax.get_legend()
        assert len(legend.get_texts()) == 12
        box = legend.get_window_extent(renderer)
        assert i * width * fig.dpi <= box.x0 < box.x1 <= (i + 1) * width * fig.dpi
        letter, = ax.texts
        assert 0 < box.y0 < box.y1 < letter.get_window_extent(renderer).y0
        assert letter.get_window_extent(renderer).y1 < ax.xaxis.get_tightbbox(renderer).y0


def test_inside_legend_splits_into_columns_without_losing_names_or_owners():
    cfg = (load().only(["curve-count", "name-place", "legend-place", "title-distance"])
           .set("curve-count", count=15).set("name-place", place="legend")
           .set("legend-place", place="inside").set("title-distance", distance=120)
           .set("name-results", on=True, number=["heat"], decimals=2)
           .set("curve-colors", on=True, palette="bright")
           .set("name-color", on=True, colored="name").set("legend-frame", on=True, frame="thin black"))
    scene = make_plot(cfg, 5)
    fig = scene.curves[0].handle.figure
    ax, = fig.axes
    legend = ax.get_legend()
    assert tuple(fig.get_size_inches()) == scene.spec.figsize
    for dpi in (fig.dpi, scene.spec.dpi):
        fig.set_dpi(dpi)
        FigureCanvasAgg(fig).draw()
        renderer = fig.canvas.get_renderer()
        box = legend.get_window_extent(renderer)
        assert ax.bbox.contains(*box.p0) and ax.bbox.contains(*box.p1)
        assert legend._ncols == 2 and len(legend.get_texts()) == len(scene.curves)
        assert len({curve.color for curve in scene.curves}) > 1
        assert to_hex(legend.get_frame().get_edgecolor()) == "#000000"
        for i, (text, curve) in enumerate(zip(legend.get_texts(), scene.curves)):
            assert scene.texts.owner(text)[0] == i
            assert text.get_text() == curve.label
            assert to_hex(text.get_color()) == curve.color
            assert to_hex(legend.legend_handles[i].get_color()) == curve.color
