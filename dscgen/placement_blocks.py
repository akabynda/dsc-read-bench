"""Fit complete corner stacks and opt-in legends to the checked drawing."""
import numpy as np
from matplotlib.text import Annotation, Text
from matplotlib.transforms import Bbox

from .names import auto_legend, the_legend
from .readability import _Mark, _legend_pad
from .texts import STACK_GAP_PT, text_box


def _glyphs(layout, dpi, moving, key):
    """Refresh offsets at this DPI and match the inspector's overhang allowance for upright text."""
    with layout.at(dpi) as renderer:
        if key is not None:
            with renderer._draw_disabled():
                key.draw(renderer)
        glyphs = []
        for artist in moving:
            if isinstance(artist, Text):
                if key is None:
                    text_box(artist, renderer)
                mark = layout.marks[dpi][artist]
                if artist.get_fontstyle() == "normal":
                    pad = renderer.points_to_pixels(artist.get_fontsize()) / 3
                    mark = _Mark(mark.panel, mark.axes, artist, mark.box.padded(pad))
                x, y, _, _ = mark.bounds
                rows, cols = np.nonzero(mark.masks[0])
                if rows.size:
                    glyphs.append((x + cols, y + rows))
        return glyphs


def _clear(layout, moving, key):
    for dpi in layout.densities:
        if key is not None:
            box = layout.marks[dpi][key].box.padded(_legend_pad(key, dpi))
            x, y = np.floor(box.p0).astype(int)
            right, top = np.ceil(box.p1).astype(int)
            if layout.ink(dpi)[max(0, y):top, max(0, x):right].any():
                return False
        layer = layout.obstacles(dpi)
        h, w = layer.shape
        for x, y in _glyphs(layout, dpi, moving, key):
            if x.min() < 0 or y.min() < 0 or x.max() >= w or y.max() >= h or layer[y, x].any():
                return False
    return True


def _walls(layout, dpi, moving):
    """Reserve other labels including backing, event anchors and leaders, and the interiors of insets."""
    walls = []
    with layout.at(dpi) as renderer:
        for scene in layout.scenes:
            for name, ax in scene.axes.items():
                if not ax.get_visible():
                    continue
                if name in ("inset", "inset-other", "zoom-fragment"):
                    walls.append(ax.bbox.frozen())
                walls.extend(child.bbox.frozen() for child in ax.child_axes if child not in scene.axes.values()
                             and child.get_visible() and child.patch.get_visible())
                for a in ax.texts:
                    if getattr(a, "arrow_patch", None) is not None and a.get_visible():
                        walls.append(a.get_window_extent(renderer))
        for artist, mark in layout.marks[dpi].items():
            if artist in moving:
                continue
            wall = Bbox.union([Bbox.from_bounds(*mark.bounds), mark.box.padded(STACK_GAP_PT * dpi / 72)])
            if isinstance(artist, Annotation) and artist.xycoords == "data":
                wall.update_from_data_xy([artist.axes.transData.transform(artist.xy)], ignore=False)
            walls.append(wall)
    return walls


def _empty(layer, boxes, dx, dy, free):
    """Test translated fields by summed areas. Use one cropped integral image for all rows."""
    height, width = layer.shape
    bounds = Bbox.union(boxes)
    left = max(0, int(np.floor(bounds.x0 + dx[0])))
    low = max(0, int(np.floor(bounds.y0 + dy[0])))
    right = min(width, int(np.ceil(bounds.x1 + dx[-1])))
    high = min(height, int(np.ceil(bounds.y1 + dy[-1])))
    if right <= left or high <= low:
        free.fill(False)
        return
    crop = layer[low:high, left:right]
    area = np.zeros((crop.shape[0] + 1, crop.shape[1] + 1), dtype=np.int32)
    np.cumsum(crop, axis=1, out=area[1:, 1:])
    np.cumsum(area, axis=0, out=area)
    for box in boxes:
        x, y = np.floor(box.x0 + dx).astype(int), np.floor(box.y0 + dy).astype(int)
        r, t = np.ceil(box.x1 + dx).astype(int), np.ceil(box.y1 + dy).astype(int)
        # A slanted glyph can extend beyond its measured advance, even outside the canvas.
        free[:, (x < left) | (r > right)] = False
        free[(y < low) | (t > high)] = False
        rows, cols = free.nonzero()
        if not rows.size:
            return
        x, y, r, t = x[cols] - left, y[rows] - low, r[cols] - left, t[rows] - low
        free[rows, cols] = (area[t, r] - area[t, x]) == (area[y, r] - area[y, x])


def _shifts(layout, scene, ax, moving, key, corner):
    """One layout pixel per step. Intersect both grids before checking any move on live artists."""
    base = layout.fig.dpi
    frame = ax.bbox.frozen()
    xs = np.arange(-int(frame.width), int(frame.width) + 1)
    ys = np.arange(-int(frame.height), int(frame.height) + 1)
    free = None
    for dpi in layout.densities:
        scale = dpi / base
        view = layout.marks[dpi]
        box = Bbox.union([view[a].box for a in moving])
        pad = _legend_pad(key, dpi) if key is not None else 1
        field = box.padded(pad)
        axes = Bbox.from_extents(*(frame.extents * scale))
        edge = axes.padded(-STACK_GAP_PT * dpi / 72)
        dx, dy = xs * scale, ys * scale
        keep_x = (field.x0 + dx >= edge.x0) & (field.x1 + dx <= edge.x1)
        keep_y = (field.y0 + dy >= edge.y0) & (field.y1 + dy <= edge.y1)
        if corner:
            left, upper = corner.endswith("left"), corner.startswith("upper")
            keep_x &= (box.x0 + box.x1 + 2 * dx < edge.x0 + edge.x1) == left
            keep_y &= (box.y0 + box.y1 + 2 * dy > edge.y0 + edge.y1) == upper
            # The mass list has a tighter corner contract than the centre of a table.
            mass = scene.runs.get("mass-text")
            if mass is not None and mass.values.get("corner") == [corner]:
                keep_x &= (box.x0 + dx - axes.x0 if left else axes.x1 - box.x1 - dx) < .05 * axes.width
                keep_y &= (axes.y1 - box.y1 - dy if upper else box.y0 + dy - axes.y0) < .2 * axes.height
        xs, ys, dx, dy = xs[keep_x], ys[keep_y], dx[keep_x], dy[keep_y]
        if not xs.size or not ys.size:
            return
        free = np.ones((ys.size, xs.size), dtype=bool) if free is None else free[np.ix_(keep_y, keep_x)]
        _empty(layout.ink(dpi), [field], dx, dy, free)
        if not free.any():
            return
        for wall in _walls(layout, dpi, moving):
            i, j = dx.searchsorted([wall.x0 - field.x1, wall.x1 - field.x0])
            k, l = dy.searchsorted([wall.y0 - field.y1, wall.y1 - field.y0])
            free[k:l, i:j] = False
        # A strip boundary can cross a legend or table, but must fall between its rows.
        bands = [Bbox.from_extents(x.min(), y.min(), x.max() + 1, y.max() + 1)
                 for x, y in _glyphs(layout, dpi, moving, key)]
        if bands:
            _empty(layout.obstacles(dpi), bands, np.rint(dx), np.rint(dy), free)
        if not free.any():
            return
    rows, cols = np.nonzero(free)
    distance = xs[cols] ** 2 + ys[rows] ** 2
    # Font hinting can change a rounded shift. Bound the number of full two-DPI rechecks.
    for i in np.argsort(distance, kind="stable")[:3]:
        if distance[i]:
            yield np.array([xs[cols[i]], ys[rows[i]]]) * 72 / base


def _place(layout, scene, ax, cells, frames=(), corner=None, key=None):
    moving = {a for a in (*cells, *frames, key) if a in layout.marks[layout.dpi]}
    if not moving or any(not moving.issubset(view) for view in layout.marks.values()) or _clear(layout, moving, key):
        return
    if key is not None:
        original = key.get_bbox_to_anchor()
        anchor = original.transformed(key.axes.transAxes.inverted())

        def move(delta):
            key.set_bbox_to_anchor(anchor.translated(*(delta * layout.fig.dpi / 72 / key.axes.bbox.size)).bounds)

        def undo():
            key.set_bbox_to_anchor(None if original is key.axes.bbox else anchor.bounds)
    else:
        offsets = {a: a.xyann for a in cells}
        origins = {a: a.get_xy() for a in frames}

        def move(delta):
            for artist, xy in offsets.items():
                artist.xyann = tuple(xy + delta)
            for patch, xy in origins.items():
                patch.set_xy(xy + delta / (72 * layout.fig.get_size_inches()))

        def undo():
            for artist, xy in offsets.items():
                artist.xyann = xy
            for patch, xy in origins.items():
                patch.set_xy(xy)

    for shift in _shifts(layout, scene, ax, moving, key, corner):
        if layout.try_move(moving, lambda: move(shift), undo, lambda current: _clear(current, moving, key)):
            if key is not None:
                old = scene.layout.get("corner")
                if not scene.texts._corner_stacks.get(("main", old)):
                    scene.spec.corners_taken.discard(old)
                box = layout.marks[layout.fig.dpi][key].box
                x, y = ax.transAxes.inverted().transform((box.p0 + box.p1) / 2)
                corner = ("upper " if y >= .5 else "lower ") + ("left" if x < .5 else "right")
                scene.spec.corners_taken.add(corner)
                scene.layout["corner"] = corner
            return


def place_blocks(layout):
    """Translate a corner stack as a unit. Only the automatic legend may change corners."""
    for scene in layout.scenes:
        texts = scene.texts
        for (name, corner), stack in texts._corner_stacks.items():
            cells = [a for first in stack for a in texts._corner_rows.get(first, [first])]
            frames = [texts._corner_frames[first] for first in stack if first in texts._corner_frames]
            _place(layout, scene, scene.axes[name], cells, frames, corner)
        if auto_legend(scene):
            key = the_legend(scene.axes)
            if key is not None and key is not getattr(texts, "event_legend", None):
                cells = [m.artist for m in layout.marks[layout.dpi].values() if m.legend is key]
                _place(layout, scene, scene.axes["main"], cells, key=key)
