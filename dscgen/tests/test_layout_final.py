"""Artists tied to labels follow their final spacing before canvas fitting."""
import pytest
from matplotlib.figure import Figure

from dscgen import load, make_plot


@pytest.mark.parametrize("distance", [4, 60])
@pytest.mark.parametrize("panels", [1, 2])
def test_below_legend_stays_below_the_final_axis_label(monkeypatch, distance, panels):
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
            found.append(gap)
        return original(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", save)
    cfg = (load().only(["name-place", "legend-place", "title-distance", "curve-count"])
           .set("name-place", place="legend").set("legend-place", place="below")
           .set("title-distance", distance=distance).set("curve-count", count=3))
    if panels > 1:
        cfg = cfg.set("panels", on=True, rows=1, cols=panels)
    scene = make_plot(cfg, 4)
    assert len(found) == panels
    assert all("draw_layout" in panel._closed for panel in scene.panels)
