"""Item 72, legend-place."""
import contextlib
import warnings

import numpy as np
import pytest

from dscgen import MUTATORS, ConfigError, PlotFailed, load, make_plot
from dscgen.mutator import Mutator
from dscgen.mutators.legend_place import PAD


def overlap(a, b, tol=0.5):
    return a[0] < b[2] - tol and b[0] < a[2] - tol and a[1] < b[3] - tol and b[1] < a[3] - tol


def _boxes(scene, m):
    """The boxes of the legend, the axes, the x axis with its label, the title and the figure, display pixels, at the
    end, and the legend's columns."""
    def keep(scene, fig, axes):
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        ax = axes["main"]
        legend = next((a.get_legend() for a in axes.values() if a.get_legend() is not None), None)
        scene.info["boxes"] = dict(legend=None if legend is None else tuple(legend.get_window_extent(r).extents),
                                   axes=tuple(ax.bbox.extents), xaxis=tuple(ax.xaxis.get_tightbbox(r).extents),
                                   figure=tuple(fig.bbox.extents), title=tuple(ax.title.get_window_extent(r).extents),
                                   columns=None if legend is None else legend._ncols)
    scene.on("draw_final", keep)


def _big_names(scene, m):
    """Curve names at 14 points, as a font item sets them."""
    scene.texts.style("curve names", fontsize=14)


def _long_heading(scene, m):
    """A legend heading wider than the figure."""
    if scene.spec.legend is not None:
        scene.spec.legend["title"] = "A heading " * 30


@contextlib.contextmanager
def boxed(cfg, *more):
    ms = [Mutator(9903, "test-legend-boxes", "draw", {}, _boxes), *more]
    for m in ms:
        MUTATORS[m.key] = m
    try:
        yield cfg.update({"mutators": {m.key: {"on": True, "p": 1} for m in ms}})
    finally:
        for m in ms:
            MUTATORS.pop(m.key)


def made(cfg, seeds):
    """The plots of these seeds that could be made, and how many were skipped by PlotFailed."""
    out, skipped = [], 0
    for seed in seeds:
        try:
            out.append(make_plot(cfg, seed))
        except PlotFailed:
            skipped += 1
    return out, skipped


def cfg_with(curves=(1, 6), place=None, names=("legend",)):
    cfg = load().only(["curve-count", "name-place", "legend-place"]).set("curve-count", count=list(curves))
    cfg = cfg.set("name-place", place=list(names))
    return cfg.set("legend-place", place=[place]) if place else cfg


def inside(box, frame, tol=0.5):
    return frame[0] - tol <= box[0] and box[2] <= frame[2] + tol and frame[1] - tol <= box[1] and box[3] <= frame[3] + tol


def test_inside_at_a_random_place_whole_inside():
    corners = []
    with boxed(cfg_with(place="inside")) as cfg:
        for seed in range(12):
            s = make_plot(cfg, seed)
            b = s.info["boxes"]
            leg, ax = b["legend"], b["axes"]
            assert inside(leg, ax)
            (u, v), = s.runs["legend-place"].values["at"]
            w, h = (leg[2] - leg[0]) / (ax[2] - ax[0]), (leg[3] - leg[1]) / (ax[3] - ax[1])
            x, y = (leg[0] - ax[0]) / (ax[2] - ax[0]), (leg[1] - ax[1]) / (ax[3] - ax[1])
            assert x == pytest.approx(PAD + u * (1 - w - 2 * PAD), abs=2e-3)
            assert y == pytest.approx(PAD + v * (1 - h - 2 * PAD), abs=2e-3)
            corner = ("upper " if v >= 0.5 else "lower ") + ("left" if u < 0.5 else "right")
            assert s.spec.corners_taken == {corner} and s.layout["corner"] == corner
            corners.append(corner)
    assert len(set(corners)) >= 3


def test_outside_right():
    with boxed(cfg_with(place="outside right")) as cfg:
        for seed in range(6):
            s = make_plot(cfg, seed)
            b = s.info["boxes"]
            leg, ax = b["legend"], b["axes"]
            assert leg[0] > ax[2] and inside(leg, b["figure"]) and inside(b["title"], b["figure"])
            assert (leg[1] + leg[3]) / 2 == pytest.approx((ax[1] + ax[3]) / 2, abs=1)  # centred on the frame
            assert not s.spec.corners_taken and s.layout["corner"] == ""


def test_below_the_x_axis():
    with boxed(cfg_with((2, 15), place="below")) as cfg:
        wide = 0
        for seed in range(8):
            s = make_plot(cfg, seed)
            b = s.info["boxes"]
            leg, ax, xaxis = b["legend"], b["axes"], b["xaxis"]
            assert leg[3] <= xaxis[1] + 0.5 and not overlap(leg, xaxis) and inside(leg, b["figure"])
            assert (leg[0] + leg[2]) / 2 == pytest.approx((ax[0] + ax[2]) / 2, abs=1)  # centred under the frame
            n = len(s.curves)
            k = b["columns"]
            assert 1 <= k <= min(n, 6) and (k == 1 or np.ceil(n / (k - 1)) > np.ceil(n / k))  # fewest for its rows
            assert (leg[2] - leg[0]) <= 0.9 * (b["figure"][2] - b["figure"][0]) + 1
            wide += k > 1
        assert wide


def test_long_names_right_of_the_frame_keep_the_title_in_the_figure():
    cfg = cfg_with((10, 15), place="outside right").set("name-results", on=True)
    with boxed(cfg) as cfg:
        plots, skipped = made(cfg, range(10))
    assert skipped <= 3
    for s in plots:
        b = s.info["boxes"]
        assert inside(b["legend"], b["figure"]) and inside(b["title"], b["figure"])


def test_columns_at_the_names_font_size_and_the_heading(monkeypatch):
    cfg = cfg_with((12, 15), place="below").set("name-results", on=True, number=["heat"], decimals=[2, 2])
    with boxed(cfg) as plain:
        small = [make_plot(plain, seed).info["boxes"] for seed in range(4)]
    with boxed(cfg, Mutator(9910, "test-big-names", "draw", {}, _big_names)) as big:
        large = [make_plot(big, seed).info["boxes"] for seed in range(4)]
    for a, b in zip(small, large):
        assert b["columns"] < a["columns"]  # bigger names, fewer columns
        for box in (a, b):
            assert box["legend"][2] - box["legend"][0] <= 0.9 * (box["figure"][2] - box["figure"][0]) + 1
    from dscgen.mutators import legend_place
    columns = []
    original = legend_place.columns_that_fit

    def measure(*args):
        columns.append(original(*args))
        return columns[-1]

    monkeypatch.setattr(legend_place, "columns_that_fit", measure)
    with boxed(cfg, Mutator(9911, "test-long-heading", "layout", {}, _long_heading)) as cfg:
        with warnings.catch_warnings():  # a legend wider than the figure: tight_layout says it cannot fit it
            warnings.simplefilter("ignore", UserWarning)
            with pytest.raises(PlotFailed, match="fixed canvas"):
                make_plot(cfg, 1)
            assert columns == [1]  # even a single column cannot accommodate this heading


def test_a_plot_without_a_legend_is_not_changed():
    for seed in range(4):
        cfg = cfg_with((3, 3), names=["start"])
        assert make_plot(cfg.set("legend-place", place=["below"]), seed).output == \
            make_plot(cfg.set("legend-place", on=False), seed).output


def test_inside_legend_that_cannot_fit_any_column_count_fails():
    heading = Mutator(9911, "test-long-heading", "layout", {}, _long_heading)
    with boxed(cfg_with((3, 3), place="inside"), heading) as cfg:
        with pytest.warns(UserWarning, match="Tight layout"), pytest.raises(PlotFailed, match="no column count"):
            make_plot(cfg, 1)


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        cfg_with(place="above")
