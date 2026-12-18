"""Sampling and placement shared by zoom views and insets."""
import numpy as np
from matplotlib.transforms import Bbox, TransformedBbox

from .event_layout import fit_final, fit_formats, fixed_boxes, inset_labels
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


def copy_lines(source, target, x0, x1, *, scene=None, name=None):
    """Every line drawn on `source` drawn again on `target` with its look, without a label; returns the y values of the
    copies within [x0, x1] (plot units), finite ones only."""
    ys = []
    for h in source.get_lines():
        x, y = (np.asarray(v, float) for v in h.get_data())
        line, = target.plot(x, y, color=h.get_color(), ls=h.get_linestyle(), lw=h.get_linewidth(), marker=h.get_marker(),
                            ms=h.get_markersize(), alpha=h.get_alpha(), zorder=h.get_zorder())
        if scene is not None:
            scene.copies.append((name, h, line))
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


def _curve_pixels(scene, renderer):
    """Render the clipped curves once per dpi, including marker geometry, line widths, dashes and breaks."""
    renderer.clear()
    for handle in scene.line_handles:
        if handle.get_visible() and handle.axes.get_visible():
            handle.draw(renderer)
    return np.nonzero(np.asarray(renderer.buffer_rgba())[:, :, 3])


def _clear_numbers(labels, renderer, curves):
    """Check actual glyph coverage, not the whitespace of a padded tick box."""
    boxes = []
    for label in labels:
        box = label.get_window_extent(renderer)
        if any(other.overlaps(box) for other in boxes):
            return False
        boxes.append(box)
    renderer.clear()
    for label in labels:
        label.draw(renderer)
    return not np.asarray(renderer.buffer_rgba())[:, :, 3][curves].any()


def _sides(inset, choice):
    if choice is None:  # retain hidden numbers and explicit sides
        return
    xside, yside, align = choice
    inset.xaxis.set_ticks_position(xside)
    inset.yaxis.set_ticks_position(yside)
    inset.xaxis.set_label_position(xside)
    inset.yaxis.set_label_position(yside)
    for tick in inset.xaxis.get_major_ticks():
        tick.label1.set_ha(align)
        tick.label2.set_ha(align)


def _number_sides(scene, inset):
    if any(scene.runs.get(k) and scene.runs[k].applied for k in ("tick-sides", "frame-sides", "y-numbers")):
        return [None]  # keep every explicit setting, including hidden labels
    options = [("bottom", "left", "center"), ("bottom", "right", "center"),
               ("top", "right", "center"), ("top", "left", "center")]
    if len({t.get_pad() for t in visible_ticks(inset.xaxis)}) > 1:
        options.append(("bottom", "right", "right"))
    return options


def _measure_inset(scene, inset, main, size, densities):
    """Measure the frame and individual labels, including their protrusions at both resolutions."""
    fig = main.figure
    position_inset(inset, main, (0.3, 0.3, size, size))
    renderer = fig.canvas.get_renderer()
    for axis in (inset.xaxis, inset.yaxis):
        separate_numbers(axis, renderer)
    options = _number_sides(scene, inset)
    parts = {side: [(0, 0, size, size)] for side in options}
    for density in densities:
        fig.set_dpi(density)
        renderer = fig.canvas.get_renderer()
        origin = np.tile(inset.bbox.extents[:2], 2)
        scale = np.tile(main.bbox.size, 2)
        for side in options:
            _sides(inset, side)
            scene.texts.apply_styles()
            inset.get_tightbbox(renderer)
            parts[side].extend((a.get_window_extent(renderer).extents - origin) / scale for a in inset_labels(inset))
    return parts


def _positions(parts, main, size, grid, corners, order, fixed, offsets):
    """Test the actual occupied rectangles. The grid score still covers the full outer footprint."""
    trials = []
    obstacles = np.asarray(fixed).reshape(-1, 4)
    for side, shape in parts.items():
        labels = np.asarray(shape)
        left, low, right, high = labels.T
        over = (-left.min(), -low.min(), right.max() - size, high.max() - size)
        if max(sum(over[::2]), sum(over[1::2])) + size > 1 - 2 * EDGE:
            continue
        for dx, dy in offsets:
            places = {}
            positions = {}
            for k in corners:
                (x, y, w, h), (l, b, r, t) = corner_bounds(k, size, over)
                u, v = dx if k.endswith("left") else -dx, dy if k.startswith("lower") else -dy
                positions[k] = (x + u, y + v, w, h)
                places[k] = (l + u, b + v, r + u, t + v)
            scores = {k: taken(grid, places[k]) for k in corners}
            for corner in order:
                x, y, _, _ = bounds = positions[corner]
                if not (EDGE <= x <= 1 - EDGE - size and EDGE <= y <= 1 - EDGE - size):
                    continue
                boxes = (labels + (x, y, x, y)) * np.tile(main.bbox.size, 2) + np.tile(main.bbox.extents[:2], 2)
                if obstacles.size:
                    a, b, r, t = boxes.T[:, :, None]
                    x0, y0, x1, y1 = obstacles.T
                    if np.any((a < x1) & (r > x0) & (b < y1) & (t > y0)):
                        continue
                trials.append((scores[corner], dx + dy, side, corner, bounds, places, scores, boxes))
    return sorted(trials, key=lambda t: t[:2])


def _find_corner(scene, inset, size, grid, corners, order, fixed, densities, pixels):
    fig, main = inset.figure, scene.axes["main"]
    fig.set_dpi(densities[0])
    parts = _measure_inset(scene, inset, main, size, densities)
    # Only the inset moves during this search. Parent transforms and label styles stay fixed.
    measured = {}
    offsets = [(0, 0)]
    # Only use a larger inset margin after exhausting the original four corners.
    steps = [v for v in (0, 0.02, 0.05, 0.1, 0.15, 0.2) if v <= 0.5 - size - EDGE]
    shifted = [(x, y) for x in steps for y in steps if x or y]
    for moves in (offsets, shifted):
        best = None
        for trial in _positions(parts, main, size, grid, corners, order, fixed, moves):
            score, _, side, corner, bounds, places, scores, boxes = trial
            if best is not None and best[0] < score:
                break
            _sides(inset, side)
            position_inset(inset, main, bounds)
            for dpi in densities:
                fig.set_dpi(dpi)
                renderer = fig.canvas.get_renderer()
                if dpi not in pixels:
                    pixels[dpi] = _curve_pixels(scene, renderer)
                inset.get_tightbbox(renderer)
                labels = list(inset_labels(inset))
                if not _clear_numbers(labels, renderer, pixels[dpi]):
                    break
                if dpi == densities[0]:
                    paths = [h.get_path().transformed(h.get_transform()) for h in scene.line_handles if h.get_visible()]
                    ticks = [a.get_window_extent(renderer).padded(renderer.points_to_pixels(1)) for a in labels
                             if a not in (inset.xaxis.label, inset.yaxis.label)]
                    hits = sum(any(p.intersects_bbox(b, filled=False) for p in paths) for b in ticks)
            else:
                if hasattr(scene.texts, "event_options") and fit_formats(
                        scene, fig, [*fixed, *boxes], measured=measured) is not None:
                    continue
                if best is None or hits < best[1]:
                    best = score, hits, side, corner, bounds, places, scores
                if not hits or hasattr(scene.texts, "event_options"):
                    break
        if best is not None:
            return best
        fig.set_dpi(densities[-1])


def place_corner(scene, m, inset, size, corners, order):
    """Keep the original size whenever possible. A fixed size has no alternatives."""
    main = scene.axes["main"]
    fig = main.figure
    old, dpi = fig.dpi, scene.panels[0].spec.dpi
    if hasattr(scene.texts, "event_options"):
        # A corner cannot free space already taken by a legend or a fixed annotation.
        fit_final(scene, fig, scene.axes)
    fixed = fixed_boxes(scene, fig)
    densities = list(dict.fromkeys((dpi, old)))
    try:
        fig.set_dpi(dpi)
        grid = drawn_grid(scene, fig, main)
        inset.set_visible(True)
        pixels = {}
        for candidate in dict.fromkeys((size, *np.linspace(size, m.settings["size"][0], 5)[1:])):
            fit = _find_corner(scene, inset, candidate, grid, corners, order, fixed, densities, pixels)
            if fit is None:
                continue
            _, hits, side, corner, bounds, places, scores = fit
            _sides(inset, side)
            position_inset(inset, main, bounds)
            if candidate != size:
                m.record("layout_changes", dict(parameter="size", drawn=size, effective=float(candidate)))
                m.values["size"] = [float(candidate)]
            m.record("corner", corner)
            m.record("drawn_cells", [scores[k] for k in corners])
            m.record("places", [[float(v) for v in places[k]] for k in corners])
            m.record("number_sides", list(side[:2]) if side else ["bottom", "left"])
            m.record("numbers_near_lines", hits)
            return places[corner]
        raise PlotFailed(f"{m.mutator.key}: no corner fits the inset and all its numbers clear of text and curves")
    finally:
        fig.set_dpi(old)
