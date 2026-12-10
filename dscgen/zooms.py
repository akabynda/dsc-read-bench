"""Sampling and placement shared by zoom views and insets."""
import numpy as np
from matplotlib.transforms import Bbox, TransformedBbox

CELLS = 200
EDGE = 0.015


def position_inset(inset, parent, bounds):
    """Move an already configured inset, keeping its bounds relative to its parent through layout changes."""
    inset.set_axes_locator(lambda ax, renderer: TransformedBbox(
        Bbox.from_bounds(*bounds), parent.transAxes - ax.figure.transSubfigure))
    inset.apply_aspect(inset.get_axes_locator()(inset, inset.figure.canvas.get_renderer()))


def drawn_events(scene):
    """(line, event) for every drawn event of every line of the plot: curves and their branches."""
    return [(line, ev) for c in scene.curves for line in c.lines for ev in line.drawn_events]


def stretch(line, ev, r):
    """[lo, hi] in °C: r widths of the event around its place, not past the ends of the line's recording."""
    half = r * ev.p["width_K"] / 2
    return max(ev.center - half, float(line.T[0])), min(ev.center + half, float(line.T[-1]))


def copy_lines(source, target, x0, x1):
    """Every line drawn on `source` drawn again on `target` with its look, without a label; returns the y values of the
    copies within [x0, x1] (plot units), finite ones only."""
    ys = []
    for h in source.get_lines():
        x, y = (np.asarray(v, float) for v in h.get_data())
        target.plot(x, y, color=h.get_color(), ls=h.get_linestyle(), lw=h.get_linewidth(), marker=h.get_marker(),
                    ms=h.get_markersize(), alpha=h.get_alpha(), zorder=h.get_zorder())
        inside = (x >= x0) & (x <= x1) & np.isfinite(y)
        ys.append(y[inside])
    return np.concatenate(ys) if ys else np.array([])


def drawn_grid(scene, fig, main):
    """A CELLS × CELLS grid over the main axes (row 0 at the bottom): True where something is drawn: a point of a line
    of any axes on the main box (lines filled in between, so steep flanks count), or the box of a text, a legend, a
    patch or another axes drawn inside it."""
    renderer = fig.canvas.get_renderer()
    to_axes = main.transAxes.inverted().transform
    grid = np.zeros((CELLS, CELLS), bool)
    box = main.get_position().bounds
    over = [a for a in fig.axes if a is main or a.get_position().bounds == box]  # twins share the box
    for a in over:
        for h in a.get_lines():
            xy = np.asarray(h.get_xydata(), float)
            xy = xy[np.all(np.isfinite(xy), axis=1)]
            if len(xy) < 1:
                continue
            f = to_axes(a.transData.transform(xy))
            if len(f) > 1:  # points every half cell along each segment
                n = np.maximum(np.ceil(np.abs(np.diff(f, axis=0)).max(axis=1) * CELLS * 2), 1).astype(int)
                i = np.repeat(np.arange(len(n)), n)
                t = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + 1) / np.repeat(n, n)
                f = np.concatenate([f[:1], f[i] + t[:, None] * (f[i + 1] - f[i])])
            ok = np.all((f >= 0) & (f < 1), axis=1)
            cells = (f[ok] * CELLS).astype(int)
            grid[cells[:, 1], cells[:, 0]] = True
    boxes = [t.get_window_extent(renderer) for a in over for t in a.texts if t.get_visible() and t.get_text()]
    boxes += [a.get_legend().get_window_extent(renderer) for a in over if a.get_legend() is not None]
    boxes += [p.get_window_extent(renderer) for a in over for p in a.patches if p.get_visible()]
    boxes += [a.get_window_extent(renderer) for a in scene.axes.values() if a not in over and a.figure is fig
              and a.get_position().overlaps(main.get_position())]
    for b in boxes:
        (x0, y0), (x1, y1) = to_axes([[b.x0, b.y0], [b.x1, b.y1]])
        c0, c1 = (int(np.clip(v * CELLS, 0, CELLS)) for v in sorted((x0, x1)))
        r0, r1 = (int(np.clip(v * CELLS, 0, CELLS)) for v in sorted((y0, y1)))
        grid[r0:r1 + 1, c0:c1 + 1] = True
    return grid


def corner_bounds(corner, size, over):
    """(x0, y0, w, h) of an inset of `size` in a corner, in shares of the axes, so that its box with its tick numbers
    (`over`: how far they reach out of the box on the left, bottom, right and top) stays EDGE inside the frame. Returns
    the bounds and the place the inset takes with its numbers."""
    left, bottom, right, top = over
    x0 = EDGE + left if corner.endswith("left") else 1 - EDGE - right - size
    y0 = EDGE + bottom if corner.startswith("lower") else 1 - EDGE - top - size
    return (x0, y0, size, size), (x0 - left, y0 - bottom, x0 + size + right, y0 + size + top)


def taken(grid, place):
    x0, y0, x1, y1 = (int(np.clip(v * CELLS, 0, CELLS)) for v in place)
    return int(grid[y0:y1, x0:x1].sum())
