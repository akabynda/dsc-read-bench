"""Artists tied to labels follow their final spacing before canvas fitting."""
import pytest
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
    assert len(found) == panels
    assert all("draw_layout" in panel._closed for panel in scene.panels)
