"""A legend deliberately outside the axes is bounded by the figure."""
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from dscgen import PlotFailed
from dscgen.fitting import check_fits


def figure_with_legend(outside):
    fig = Figure(figsize=(6, 6), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0.15, 0.4, 0.45, 0.15])
    for k in range(10):
        ax.plot([0, 1], [k, k + 1], label=f"Curve {k + 1}")
    if outside:
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    else:
        ax.legend(loc="center")
    fig.canvas.draw()
    return fig, ax


def test_tall_external_legend_fits_within_figure():
    fig, ax = figure_with_legend(True)
    assert ax.get_legend().get_window_extent().height > ax.bbox.height
    check_fits(None, fig, {"main": ax})


def test_tall_internal_legend_does_not_fit_inside_its_axes():
    fig, ax = figure_with_legend(False)
    with pytest.raises(PlotFailed, match="taller than the axes"):
        check_fits(None, fig, {"main": ax})
