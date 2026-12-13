"""Item 55, axis-line-place."""
import io

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
from PIL import Image

from dscgen import ConfigError, PlotFailed, load, make_plot
from dscgen.labels import final_points

from dscgen.mutator import Mutator

from .helpers import ink
from .helpers_pixels import box
from .helpers_scale import with_on
from .test_points import check_scene, ink_near

KEY = "axis-line-place"


def cfg_with(place, which=("horizontal", "vertical", "both"), distance=(0.02, 0.1), more=()):
    return load().only([KEY, *more]).set(KEY, place=list(place), which=list(which), distance=list(distance))


def dark(s):
    a = np.asarray(Image.open(io.BytesIO(s.output)).convert("RGB"), float)
    return a.max(axis=2) < 110


def line_row(d, rows, x0, x1):
    """The middle of the dark horizontal line among `rows` that runs across the frame from x0 to x1 (pixels), or
    None: the rows dark in at least 90 % of the columns, weighted."""
    cols = slice(int(np.ceil(x0)) + 1, int(np.floor(x1)) - 1)
    full = [r for r in rows if 0 <= r < d.shape[0] and d[r, cols].mean() > 0.9]
    return None if not full else (min(full) + max(full) + 1) / 2


def line_col(d, cols, y0, y1):
    rows = slice(int(np.ceil(y0)) + 1, int(np.floor(y1)) - 1)
    full = [c for c in cols if 0 <= c < d.shape[1] and d[rows, c].mean() > 0.9]
    return None if not full else (min(full) + max(full) + 1) / 2


def frame_kept(d, x0, x1, top, bottom):
    """All four sides of the frame are drawn on the box edges."""
    return (line_row(d, range(int(top) - 1, int(top) + 2), x0, x1) is not None
            and line_row(d, range(int(bottom) - 1, int(bottom) + 2), x0, x1) is not None
            and line_col(d, range(int(x0) - 1, int(x0) + 2), top, bottom) is not None
            and line_col(d, range(int(x1) - 1, int(x1) + 2), top, bottom) is not None)


def test_lines_move_outward_by_the_drawn_share_of_the_plots_side():
    seen = set()
    for seed in range(12):
        s = make_plot(cfg_with(["outside"]), seed)
        v = s.runs[KEY].values
        (which,), (distance,) = v["which"], v["distance"]
        seen.add(which)
        x0, x1, top, bottom = box(s)
        d = dark(s)
        width, height = x1 - x0, bottom - top
        below = line_row(d, range(int(bottom) + 2, int(bottom + 0.5 * height)), x0, x1)
        left_of = line_col(d, range(int(x0 - 0.5 * width), int(x0) - 1), top, bottom)
        if which in ("horizontal", "both"):
            assert (below - bottom) / height == pytest.approx(distance, abs=1.5 / height), (seed, which)
        else:
            assert below is None
        if which in ("vertical", "both"):
            assert (x0 - left_of) / width == pytest.approx(distance, abs=1.5 / width), (seed, which)
        else:
            assert left_of is None
        assert frame_kept(d, x0, x1, top, bottom), seed  # the moved line is drawn outside the whole frame
    assert seen == {"horizontal", "vertical", "both"}


def test_through_zero_the_horizontal_line_is_at_the_vertical_zero():
    moved = 0
    for seed in range(12):
        s = make_plot(cfg_with(["through zero"]), seed)
        x0, x1, top, bottom = box(s)
        d = dark(s)
        lo, hi = s.geometry["ylim"]
        (at_zero,) = s.runs[KEY].values["at_zero"]
        assert at_zero == (min(lo, hi) < 0 < max(lo, hi))
        on_edge = line_row(d, range(int(bottom) - 1, int(bottom) + 2), x0, x1)
        if at_zero:
            zero = bottom - (0 - lo) / (hi - lo) * (bottom - top)  # the pixel row of 0 on the vertical numbers
            assert line_row(d, range(int(zero) - 2, int(zero) + 3), x0, x1) == pytest.approx(zero, abs=1.5)
            moved += 1
        else:  # no line across the frame
            assert line_row(d, range(int(top) + 3, int(bottom) - 2), x0, x1) is None
        assert on_edge is not None and frame_kept(d, x0, x1, top, bottom), seed
    assert moved >= 4


def test_without_zero_on_the_plot_the_line_stays_on_the_edge():
    cfg = cfg_with(["through zero"], more=["y-offset"]).set("y-offset", offset=[3, 3])  # zero off the plot
    for seed in range(4):
        s = make_plot(cfg, seed)
        lo, hi = s.geometry["ylim"]
        assert not min(lo, hi) < 0 < max(lo, hi) and s.runs[KEY].values["at_zero"] == [False]
        x0, x1, top, bottom = box(s)
        d = dark(s)
        assert frame_kept(d, x0, x1, top, bottom) and line_row(d, range(int(top) + 3, int(bottom) - 2), x0, x1) is None


@pytest.mark.parametrize("seed", [5, 15])
def test_zero_axis_numbers_and_title_clear_the_final_strokes(seed):
    cfg = cfg_with(["through zero"], more=["event-number", "curve-count"])
    cfg = cfg.set("event-number", count=2).set("curve-count", count=2)
    s = make_plot(cfg, seed)
    assert s.runs[KEY].values["at_zero"] == [True]
    ax = s.curves[0].handle.axes
    fig = ax.figure
    fig.set_dpi(s.spec.dpi)
    FigureCanvasAgg(fig).draw()
    assert tuple(fig.canvas.get_width_height()) == s.image.size
    spine = ax.spines["bottom"]
    ys = spine.get_transform().transform(spine.get_path().vertices)[:, 1]
    assert np.allclose(ys, ax.transData.transform((0, 0))[1])
    r = RendererAgg(*s.image.size, fig.dpi)
    ticks = [t for axis in (ax.xaxis, ax.yaxis) for t in axis._update_ticks()]
    labels = [t.label1 for t in ax.xaxis._update_ticks() if t.label1.get_visible() and t.label1.get_text()]
    assert {t.get_text() for t in labels} >= ({"220", "280"} if seed == 5 else {"480", "560"})
    labels.append(ax.xaxis.label)
    fixed = [*s.line_handles, *ax.spines.values(), ax.title, ax.yaxis.label, *ax.texts]
    fixed.extend(a for t in ticks for a in (t.tick1line, t.tick2line, t.label1, t.label2) if a not in labels)
    if ax.get_legend() is not None:
        fixed.append(ax.get_legend())
    for a in fixed:
        if a.get_visible():
            a.draw(r)
    busy = np.asarray(r.buffer_rgba())[:, :, 3] > 0
    for text in labels:
        assert all(ax.bbox.contains(*p) for p in text.get_window_extent(r).get_points())
        r.clear()
        text.draw(r)
        ink = np.asarray(r.buffer_rgba())[:, :, 3] > 0
        assert ink.any() and not np.any(ink & busy), text.get_text()
        busy |= ink


def test_points_and_box_corners_stay_on_ink():
    for place in ("outside", "through zero"):
        cfg = cfg_with([place]).set("base", noise="low")
        assert sum(check_scene(make_plot(cfg, seed)) for seed in range(6)) == 6


def _red_bottom(scene, m):
    """At draw_final, as a look item would: the bottom spine red and 3 points wide."""
    def paint(scene, fig, axes):
        axes["main"].spines["bottom"].set_edgecolor("#ff0000")
        axes["main"].spines["bottom"].set_linewidth(3)
    scene.on("draw_final", paint)


RED = Mutator(9203, "test-red-bottom", "draw", {}, _red_bottom)


def test_the_frame_side_looks_as_its_spine_when_drawn():
    """A spine styled at draw_final, after this item drew the frame side: the side on the box edge follows it."""
    cfg = cfg_with(["outside"], which=["horizontal"])
    with with_on(cfg, RED) as cfg:
        for seed in range(3):
            s = make_plot(cfg, seed)
            x0, x1, top, bottom = box(s)
            a = np.asarray(Image.open(io.BytesIO(s.output)).convert("RGB"), float)
            red = (a[..., 0] > 200) & (a[..., 1] < 80) & (a[..., 2] < 80)
            cols = slice(int(x0) + 3, int(x1) - 3)
            edge = red[int(bottom) - 3:int(bottom) + 4, cols].sum(axis=0)
            assert (edge >= 4).mean() > 0.9  # about 6 px of red along the whole edge
            assert red[int(bottom) + 6:, cols].any(axis=0).mean() > 0.9  # and the moved line below


def test_warns_through_zero_with_the_offset():
    assert "through zero with y-offset" in load().only([KEY, "y-offset"]).check()
    assert "WARNING" not in load().only([KEY, "y-offset"]).set(KEY, place=["outside"]).check()
    assert "WARNING" not in load().only([KEY]).check()


def test_limits():
    for bad in ([0, 0.1], [0.1, 0.5], [0.2, 0.1]):
        with pytest.raises(ConfigError):
            cfg_with(["outside"], distance=bad)
    with pytest.raises(ConfigError):
        cfg_with(["inside"])
    with pytest.raises(ConfigError):
        cfg_with(["outside"], which=["top"])


def test_all_limit_and_axis_items_with_several_events_and_curves():
    """Items 25, 32, 33, 52, 53, 54 and 55 all on, with event-number and curve-count: plots are made or skipped with
    PlotFailed, and every event point inside the frame is on the drawn line."""
    keys = ["curve-left-end", "y-offset", "y-sign", "x-margin", "y-margin", "cut-tip", KEY, "event-number",
            "curve-count"]
    cfg = load().only(keys).set("base", noise="low").set("event-number", count=[1, 3]).set("curve-count", count=[1, 3])
    made = on_ink = 0
    for seed in range(12):
        try:
            s = make_plot(cfg, seed)
        except PlotFailed:
            continue
        made += 1
        a = ink(Image.open(io.BytesIO(s.output)))
        for (kind, *_), (x, y, inside, _) in final_points(s).items():
            if kind in ("peak", "tg") and inside:
                assert ink_near(a, x, y, r=3) > 0.5, (seed, kind)
                on_ink += 1
    assert made >= 10 and on_ink >= 12
