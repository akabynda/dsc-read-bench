"""Move event texts away from strokes without changing the selected anchors or arrow lengths."""
from math import ceil, floor

import numpy as np
from matplotlib.legend import Legend
from matplotlib.text import Annotation

from .readability import _Mark, _legend_pad
from .texts import STACK_GAP_PT, is_drawn


def _hit(mark, layer, dy=0, *, glyphs_only=False):
    """Translate a mask by whole pixels. The two-pixel tile padding can extend past the canvas."""
    x, y, w, h = mark.bounds
    y += dy
    left, low = max(x, 0), max(y, 0)
    right, top = min(x + w, layer.shape[1]), min(y + h, layer.shape[0])
    if left >= right or low >= top:
        return False
    tile = layer[low:top, left:right]
    masks = mark.masks[:1] if glyphs_only else mark.masks
    return any(mask is not None and np.any(tile & (mask[low-y:top-y, left-x:right-x] > 0))
               for mask in masks)


def _conflicts(layout, labels, masks=None, *, glyphs_only=False):
    hits = set()
    for dpi in layout.densities:
        with layout.at(dpi) as renderer:
            layer = layout.obstacles(dpi)
            for a in labels:
                # Annotation transforms contain the point-to-pixel scale of the last measurement.
                a.update_positions(renderer)
                if a.get_bbox_patch() is not None:
                    a.update_bbox_position_size(renderer)
                mark = layout.marks[dpi][a]
                # Match geometry_objects' allowance for upright overhangs as well as italics.
                if a.get_fontstyle() == "normal":
                    pad = renderer.points_to_pixels(a.get_fontsize()) / 3
                    mark = _Mark(mark.panel, mark.axes, a, mark.box.padded(pad))
                if _hit(mark, layer, glyphs_only=glyphs_only):
                    hits.add(a)
                if masks is not None:
                    masks[dpi, a] = mark
    return hits


def _walls(layout, renderer):
    """Keep inset interiors, direction leaders and checked paths to fixed arrows clear."""
    for scene in layout.scenes:
        for name, ax in scene.axes.items():
            if not ax.get_visible():
                continue
            if name in ("inset", "inset-other", "zoom-fragment"):
                yield ax.bbox
            for child in ax.child_axes:
                if child not in scene.axes.values() and child.get_visible() and child.patch.get_visible():
                    yield child.bbox
            for line in ax.lines:
                if line.get_visible() and line.get_transform() is layout.fig.transFigure:
                    yield line.get_window_extent(renderer).padded(renderer.points_to_pixels(line.get_linewidth() / 2))
            for a in ax.texts:
                if (getattr(a, "arrow_patch", None) is not None and a.get_visible()
                        and a.arrow_patch.get_visible() and is_drawn(a.get_window_extent(renderer))):
                    yield a.arrow_patch.get_window_extent(renderer).padded(renderer.points_to_pixels(1))


def _constraints(layout, labels):
    """Measure the fixed geometry once per density, including every panel and scale."""
    constraints = {}
    for dpi in layout.densities:
        with layout.at(dpi) as renderer:
            targets = {a: a.axes.transData.transform(a.xy) for a in labels}
            frames = {a.axes: a.axes.bbox.frozen() for a in labels}
            walls = [(None, *b.extents) for b in _walls(layout, renderer)]
            for a, mark in layout.marks[dpi].items():
                box = mark.box
                if isinstance(a, Legend):
                    box = box.padded(_legend_pad(a, dpi) + (4 - STACK_GAP_PT) * dpi / 72)
                walls.append((a, *box.extents))
            constraints[dpi] = targets, np.array(list(targets.values())), frames, walls
    return constraints


def _travel(layout, constraints, stack, shifts, sign):
    """Try up to two lines with gaps, stopping before a wall or a change of nearest anchor."""
    limit = 2 * (stack[0].get_fontsize() + STACK_GAP_PT)
    for dpi, (targets, anchors, frames, walls) in constraints.items():
        px = dpi / 72
        gap = STACK_GAP_PT * px
        for a in stack:
            box, frame = layout.marks[dpi][a].box, frames[a.axes]
            room = frame.y1 - box.y1 if sign > 0 else box.y0 - frame.y0
            for other, left, low, right, high in walls:
                if left < box.x1 + gap and right > box.x0 - gap and other not in stack:
                    dy = shifts.get(other, 0) * px
                    if sign > 0 and high + dy > box.y0:
                        room = min(room, low + dy - gap - box.y1)
                    elif sign < 0 and low + dy < box.y1:
                        room = min(room, box.y0 - gap - high - dy)
            # The squared-distance difference is linear along a vertical slide.
            own = targets[a]
            center = (box.p0 + box.p1) / 2
            delta = ((anchors - center) ** 2).sum(axis=1) - ((own - center) ** 2).sum()
            if np.any(delta < 0):
                return 0
            slope = 2 * sign * (anchors[:, 1] - own[1])
            ahead = slope > 0
            if ahead.any():
                room = min(room, (delta[ahead] / slope[ahead]).min())
            limit = min(limit, room / px)
    return limit


def _slide(layout, constraints, masks, stack, shifts):
    sign = 1 if stack[0].get_va() == "bottom" else -1
    limit = _travel(layout, constraints, stack, shifts, sign)
    step = 72 / max(layout.densities)
    for k in range(1, floor(limit / step) + 1):
        dy = sign * k * step
        # A fractional displacement may round either way on the other raster.
        if not any(_hit(masks[d, a], layout.obstacles(d), row)
                   for d in layout.densities for row in {floor(dy * d / 72), ceil(dy * d / 72)} for a in stack):
            return dy


def place_events(layout):
    """Keep the original event layout wherever both rasterizations are already clear."""
    groups = {}
    labels = {}
    for scene in layout.scenes:
        texts = scene.texts
        if not getattr(texts, "event_anchors", None):
            continue
        for a in texts.artists("event texts"):
            if (isinstance(a, Annotation) and a.xycoords == "data" and a.anncoords == "offset points"
                    and all(a in view for view in layout.marks.values()) and a not in labels):
                labels[a] = texts
                groups.setdefault((a.axes, texts.owner_detail(a)), []).append(a)
    # Item 83 draws a separate arrow with a prescribed length and side. Preserve its tail clearance.
    # Item 74's borderless backing travels with the glyphs. Leave outlined frames in place.
    movable = [a for a in labels if (a.get_bbox_patch() is None or not a.get_bbox_patch().get_edgecolor()[3])
               and a.arrow_patch is None
               and a.get_alpha() != 0 and a.get_va() in ("bottom", "top")]
    masks = {}
    # Only a glyph contact triggers a move. Its destination must clear the backing as well.
    if not movable or not (hits := _conflicts(layout, movable, masks, glyphs_only=True)):
        return
    constraints = _constraints(layout, labels)
    shifts = {}
    for stack in groups.values():
        for i, a in enumerate(stack):
            if a not in hits:
                continue
            # Move the obstructed label and every label farther out on this event as a unit.
            moving = stack[i:]
            if all(t in movable and t.get_va() == a.get_va() for t in moving):
                if dy := _slide(layout, constraints, masks, moving, shifts):
                    shifts.update(dict.fromkeys(moving, dy))
                    break
    if not shifts:
        return
    old = {a: a.xyann for a in shifts}

    def apply():
        for a, (x, y) in old.items():
            a.xyann = x, y + shifts[a]

    def undo():
        for a, pos in old.items():
            a.xyann = pos

    if layout.try_move(shifts, apply, undo, lambda current: not _conflicts(current, shifts)):
        for a, dy in shifts.items():
            offsets = labels[a]._event_shifts
            offsets[a] = offsets.get(a, 0) + dy
