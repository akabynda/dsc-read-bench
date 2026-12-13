"""Sampling and placement shared by zoom views and insets."""
import numpy as np
from matplotlib.transforms import Bbox, TransformedBbox

from .scene import PlotFailed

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
    boxes = []
    for name, a in scene.axes.items():
        if not a.get_visible() or not a.bbox.overlaps(main.bbox):
            continue
        # A strip is a data axes, not a solid inset. Transparent twins also contribute only their contents.
        if not scene.axes_meta[name]["rows"] and not np.allclose(a.bbox.bounds, main.bbox.bounds):
            boxes.append(a.get_tightbbox(renderer))
            continue
        for h in a.get_lines():
            if not h.get_visible():
                continue
            path = h.get_path().transformed(h.get_transform())
            f = to_axes(path.vertices)
            if len(f) > 1 and h.get_linestyle() != "None":  # do not connect markers or bridge missing sections
                valid = np.isfinite(f).all(axis=1)
                seg = np.flatnonzero(valid[1:] & valid[:-1])
                lengths = np.abs(f[seg + 1] - f[seg]).max(axis=1)
                n = np.maximum(np.ceil(lengths * CELLS * 2), 1).astype(int)
                i = np.repeat(seg, n)
                t = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + 1) / np.repeat(n, n)
                f = np.concatenate([f, f[i] + t[:, None] * (f[i + 1] - f[i])])
            ok = np.all((f >= 0) & (f < 1), axis=1)
            cells = (f[ok] * CELLS).astype(int)
            grid[cells[:, 1], cells[:, 0]] = True
        boxes += [t.get_window_extent(renderer) for t in a.texts if t.get_visible() and t.get_text()]
        legend = a.get_legend()
        if legend is not None and legend.get_visible():
            boxes.append(legend.get_window_extent(renderer))
        boxes += [p.get_window_extent(renderer) for p in a.patches if p.get_visible()]
    for b in boxes:
        if not b.overlaps(main.bbox):
            continue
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


def visible_ticks(axis):
    low, high = sorted(axis.get_view_interval())
    return [t for t in axis.get_major_ticks() if low <= t.get_loc() <= high and t.get_visible()]


def separate_numbers(axis, renderer):
    """Keep the original tick values and stagger their labels only where adjacent boxes would touch."""
    axis.get_tightbbox(renderer)
    ticks = [t for t in visible_ticks(axis) if t.label1.get_visible() and t.label1.get_text()]
    boxes = [t.label1.get_window_extent(renderer) for t in ticks]
    if not any(a.overlaps(b) for a, b in zip(boxes, boxes[1:])):
        return
    step = max(b.height if axis.axis_name == "x" else b.width for b in boxes) / renderer.points_to_pixels(1) + 0.5
    ends = []
    for tick, box in zip(ticks, boxes):
        row = next((i for i, prev in enumerate(ends) if not prev.overlaps(box)), len(ends))
        if row == len(ends):
            ends.append(box)
        ends[row] = box
        tick.set_pad(0.5 + row * step)


def place_corner(scene, m, inset, size, corners, order):
    """Measure the numbers at export dpi on the final axes and score their whole footprint."""
    main = scene.axes["main"]
    fig = main.figure
    old = fig.dpi
    try:
        fig.set_dpi(scene.panels[0].spec.dpi)
        renderer = fig.canvas.get_renderer()
        grid = drawn_grid(scene, fig, main)
        inset.set_visible(True)
        for axis in (inset.xaxis, inset.yaxis):
            separate_numbers(axis, renderer)
        options = [("bottom", "left", "center")]
        # A DSC inset has no axis titles. Its numbers may move to the opposite edge unless a mutator fixes it.
        if m.mutator.key == "inset" and not any(scene.runs.get(k) and scene.runs[k].applied
                                               for k in ("tick-sides", "frame-sides", "y-numbers")):
            options.extend([("bottom", "right", "center"), ("top", "right", "center"),
                            ("top", "left", "center")])
            if len({t.get_pad() for t in visible_ticks(inset.xaxis)}) > 1:
                options.append(("bottom", "right", "right"))

        def set_sides(xside, yside, align):
            if len(options) == 1:  # retain hidden numbers and explicit sides
                return
            inset.xaxis.set_ticks_position(xside)
            inset.yaxis.set_ticks_position(yside)
            for tick in inset.xaxis.get_major_ticks():
                tick.label1.set_ha(align)
            scene.texts.apply_styles()

        paths = [h.get_path().transformed(h.get_transform()) for h in scene.line_handles if h.get_visible()]
        trials = []
        to_axes = main.transAxes.inverted().transform
        for xside, yside, align in options:
            set_sides(xside, yside, align)
            (bx0, by0), (bx1, by1) = to_axes(inset.bbox.get_points())
            (tx0, ty0), (tx1, ty1) = to_axes(inset.get_tightbbox(renderer).get_points())
            over = (max(bx0 - tx0, 0), max(by0 - ty0, 0), max(tx1 - bx1, 0), max(ty1 - by1, 0))
            places = {k: corner_bounds(k, size, over)[1] for k in corners}
            if max(sum(over[::2]), sum(over[1::2])) + size > 1 - 2 * EDGE:
                continue
            scores = {k: taken(grid, places[k]) for k in corners}
            for corner in order:
                if scores[corner] != min(scores.values()):
                    continue
                bounds, footprint = corner_bounds(corner, size, over)
                position_inset(inset, main, bounds)
                inset.get_tightbbox(renderer)
                labels = [a for axis in (inset.xaxis, inset.yaxis) for t in visible_ticks(axis)
                          for a in (t.label1, t.label2) if a.get_visible() and a.get_text()]
                boxes = [a.get_window_extent(renderer).padded(renderer.points_to_pixels(1)) for a in labels]
                hits = sum(any(p.intersects_bbox(b, filled=False) for p in paths) for b in boxes)
                trials.append((hits, xside, yside, align, bounds, footprint, places, scores, corner))
                if not hits:
                    break
            if trials and not trials[-1][0]:
                break
        if not trials:
            raise PlotFailed(f"{m.mutator.key}: no corner fits the inset and all its numbers")
        hits, xside, yside, align, bounds, footprint, places, scores, corner = min(trials, key=lambda t: t[0])
        set_sides(xside, yside, align)
        position_inset(inset, main, bounds)
        m.record("corner", corner)
        m.record("drawn_cells", [scores[k] for k in corners])
        m.record("places", [[float(v) for v in places[k]] for k in corners])
        m.record("number_sides", [xside, yside])
        m.record("numbers_near_lines", hits)
        return footprint
    finally:
        fig.set_dpi(old)
