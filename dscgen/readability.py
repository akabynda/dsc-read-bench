"""Check visible labels on the completed figure, including their ink at the PNG resolution."""
from copy import copy
from dataclasses import dataclass
from functools import cached_property
from itertools import product

import numpy as np
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.legend import Legend
from matplotlib.patches import Rectangle
from matplotlib.text import Annotation, Text
from matplotlib.transforms import Affine2D, Bbox

from .layout_quality import layout_issue
from .scene import PlotFailed
from .texts import CORNERS, STACK_GAP_PT, is_drawn, text_box


class _TextCollision(PlotFailed):
    def __init__(self, dpi, point, mark, other):
        super().__init__(f"text collision at {dpi:g} dpi {point} px: {mark.name} and {other.name}")
        self.panel = mark.panel
        self.pair = (mark.artist, other.artist)
        self.rule = ("text-legend" if any(isinstance(a, Legend) for a in self.pair) else
                     "text-frame" if any(isinstance(a, Rectangle) for a in self.pair) else "text-text")


def _local(artist, shift):
    """Move a copy into an integer-aligned tile, keeping the drawing's subpixel offsets and clipping."""
    local = copy(artist)
    local.stale_callback = None
    if isinstance(local, Text):
        local.set_bbox(None)  # clip updates must not change the original patch shared by the shallow copy
    transform = artist.get_data_transform() if isinstance(artist, Rectangle) else artist.get_transform()
    local.set_transform(transform + shift)
    if artist.get_clip_on():
        if artist.get_clip_box() is not None:
            local.set_clip_box(artist.get_clip_box().transformed(shift))
        if artist.get_clip_path() is not None:
            path, transform = artist.get_transformed_clip_path_and_affine()
            local.set_clip_path(path, transform + shift)
    return local


@dataclass
class _Mark:
    panel: int
    axes: str
    artist: object
    box: object
    legend: object = None

    @property
    def name(self):
        text = ("legend" if isinstance(self.artist, Legend) else "table frame" if isinstance(self.artist, Rectangle)
                else repr(self.artist.get_text()))
        return f"panel {self.panel} {self.axes} {text}"

    @cached_property
    def masks(self):
        """Alpha coverage in displayed pixel rows, counted upward. Separate the letters from their frame."""
        x, y, w, h = self.bounds
        renderer = RendererAgg(w, h, self.artist.figure.dpi)
        shift = Affine2D().translate(-x, -y)
        if isinstance(self.artist, Rectangle):
            _local(self.artist, shift).draw(renderer)
            return None, np.asarray(renderer.buffer_rgba())[::-1, :, 3].copy()
        if isinstance(self.artist, Legend):
            patch = _local(self.artist.get_frame(), shift)
            # Even an unframed key reserves the interior of its field for the samples and their names.
            if not patch.get_visible() or not patch.get_edgecolor()[3]:
                patch.set_edgecolor("none")
            patch.set_visible(True)
            patch.set_alpha(None)
            patch.set_facecolor("white")
            patch.draw(renderer)
            return None, np.asarray(renderer.buffer_rgba())[::-1, :, 3].copy()

        label = _local(self.artist, shift)
        Text.draw(label, renderer)  # skip an Annotation's arrow and position update
        ink = np.asarray(renderer.buffer_rgba())[::-1, :, 3].copy()
        patch = self.artist.get_bbox_patch()
        if patch is None or not patch.get_visible():
            return ink, None
        renderer.clear()
        _local(patch, shift).draw(renderer)
        return ink, np.asarray(renderer.buffer_rgba())[::-1, :, 3].copy()

    @cached_property
    def bounds(self):
        # The advance box can miss overhanging glyphs (notably italics) and antialiasing.
        a = self.artist
        if isinstance(a, Legend):
            pad = a.get_frame().get_linewidth() / 2
        elif isinstance(a, Rectangle):
            pad = a.get_linewidth() / 2
        else:
            pad = a.get_fontsize() / 3 if a.get_fontstyle() != "normal" else 0
        x, y, r, t = self.box.padded(2 + pad * a.figure.dpi / 72).extents
        x, y = int(np.floor(x)), int(np.floor(y))
        return x, y, int(np.ceil(r)) - x, int(np.ceil(t)) - y


def _axis_labels(ax, renderer):
    if ax.axison:
        for axis in (ax.xaxis, ax.yaxis):
            if axis.get_visible():
                # The position updates of Axis.draw, without drawing tick lines or off-screen numbers.
                ticks = axis._update_ticks()
                axis._update_label_position(renderer)
                axis._update_offset_text_position(*axis._get_ticklabel_bboxes(ticks, renderer))
                axis.offsetText.set_text(axis.get_major_formatter().get_offset())
                yield axis.label
                yield axis.offsetText
                for tick in ticks:
                    if tick.get_visible():
                        yield tick.label1
                        yield tick.label2


def _marks(scenes, fig, renderer):
    owners = {ax: (s.panel or s.axes_meta[name]["panel"], name) for s in scenes for name, ax in s.axes.items()}
    added = {a: s.panel for s in scenes for group in s.texts._added.values() for a in group}
    frames = {p for s in scenes for p in s.texts._corner_frames.values()}
    seen = set()

    def labels(artists, panel, name, legend=None):
        for a in artists:
            if a in seen or not a.get_visible() or not a.get_text().strip():
                continue
            seen.add(a)
            if hasattr(a, "xyann") and not is_drawn(a.get_window_extent(renderer)):
                continue
            box = text_box(a, renderer)
            if np.isfinite(box.extents).all():
                yield _Mark(panel if name != "figure" else added.get(a, panel), name, a, box, legend)

    def legends(children, panel, name):
        for key in (c for c in children if isinstance(c, Legend) and c.get_visible()):
            with renderer._draw_disabled():
                key.draw(renderer)  # refresh the offsets of names, heading and letter handles
            yield _Mark(panel, name, key, key.get_window_extent(renderer))
            yield from labels(key.findobj(Text), panel, name, key)

    def visit(ax, panel, name):
        if not ax.get_visible():
            return
        panel, name = owners.get(ax, (panel, name))
        locator = ax.get_axes_locator()
        ax.apply_aspect(locator(ax, renderer) if locator else None)
        ax._update_title_position(renderer)
        yield from labels(_axis_labels(ax, renderer), panel, name)
        children = ax.get_children()
        yield from labels((a for a in children if isinstance(a, Text)), panel, name)
        for patch in ax.patches:
            if patch in frames and patch.get_visible():
                yield _Mark(panel, name, patch, patch.get_window_extent(renderer))
        yield from legends(children, panel, name)
        for child in ax.child_axes:
            yield from visit(child, panel, name + " inset")

    for ax in fig.axes:
        yield from visit(ax, 0, "axes")
    yield from labels((a for a in fig.get_children() if isinstance(a, Text)), 0, "figure")
    yield from legends(fig.legends, 0, "figure")


def _contact(a, b):
    """Test overlapping pixels and adjoining solid edges. Padding against padding is harmless."""
    if a.artist is b.legend or b.artist is a.legend or isinstance(a.artist, Legend) and isinstance(b.artist, Legend):
        return None
    x, y, w, h = a.bounds
    u, v, p, q = b.bounds
    left, low, right, high = max(x, u), max(y, v), min(x + w, u + p), min(y + h, v + q)
    if left >= right or low >= high:
        return None
    a_ink, a_frame = a.masks
    b_ink, b_frame = b.masks
    for first, second in ((a_ink, b_ink), (a_ink, b_frame), (a_frame, b_ink)):
        if first is None or second is None:
            continue
        one = first[low-y:high-y, left-x:right-x]
        two = second[low-v:high-v, left-u:right-u]
        hit = (one > 0) & (two > 0)
        if first is a_ink and second is b_ink:
            # At least half the pixel is covered on either side of an edge.
            solid = one >= 128
            hit[1:] |= solid[1:] & (two[:-1] >= 128)
            hit[:-1] |= solid[:-1] & (two[1:] >= 128)
            hit[:, 1:] |= solid[:, 1:] & (two[:, :-1] >= 128)
            hit[:, :-1] |= solid[:, :-1] & (two[:, 1:] >= 128)
        if hit.any():
            row, col = np.unravel_index(hit.argmax(), hit.shape)
            return int(left + col), int(low + row)


def fit_label_distance(axis, limits, dpi):
    """Keep the original pad if possible. Include each strip contributing numbers to a shared y label."""
    from .axes import label_groups

    low, high = limits
    original = axis.labelpad
    label, fig = axis.label, axis.figure
    if (low == high or not axis.axes.axison or not axis.axes.get_visible() or not axis.get_visible()
            or not label.get_visible() or not label.get_text()):
        return original
    old = fig.dpi
    group = [axis]
    if axis.axis_name == "y":
        group = [ax.yaxis for ax in label_groups(fig).get_siblings(axis.axes)
                 if ax.axison and ax.get_visible() and ax.yaxis.get_visible()]

    def clear():
        for density in dict.fromkeys((old, dpi)):
            fig.set_dpi(density)
            renderer = fig.canvas.get_renderer()
            ticks = [tick for member in group for tick in member._update_ticks()]
            axis._update_label_position(renderer)
            title = _Mark(0, "", label, text_box(label, renderer))
            for tick in ticks:
                for a in (tick.label1, tick.label2):
                    if tick.get_visible() and a.get_visible() and a.get_text().strip():
                        if _contact(title, _Mark(0, "", a, text_box(a, renderer))):
                            return False
        return True

    try:
        if clear():
            return original
        # Try one layout pixel at a time toward open space. Include both ends even for a subpixel range.
        step = 72 / old
        for end in (high, low):
            sign = 1 if end > original else -1
            for k in range(1, 65):
                axis.labelpad = end if k == 64 else min(high, max(low, original + sign * k * step))
                if clear():
                    return axis.labelpad
                if axis.labelpad == end:
                    break
        axis.labelpad = original  # the final check reports the conflict in its panel
        return original
    finally:
        fig.set_dpi(old)
        axis._update_label_position(fig.canvas.get_renderer())


def _outside(mark, width, height):
    x, y, w, h = mark.bounds
    if not isinstance(mark.artist, Text) or (0 <= x and x + w <= width and 0 <= y and y + h <= height):
        return None
    rows, cols = np.nonzero(mark.masks[0])
    cols += x
    rows += y
    outside = (cols < 0) | (cols >= width) | (rows < 0) | (rows >= height)
    if outside.any():
        i = outside.argmax()
        return int(cols[i]), int(rows[i])


def _slide(ax, corner, marks, moving, renderer):
    """Try slides just beyond obstacle edges. Keep the centre in the original corner."""
    box = Bbox.union([m.box for m in marks if m.artist in moving])
    frame = ax.bbox
    # Keep clear of the other labels and of inset interiors, as well as their labels.
    walls = [m.box for m in marks if m.legend not in moving and m.artist not in moving]
    walls.extend(a.bbox for a in ax.child_axes if a.get_visible() and a.patch.get_visible())
    left = corner.endswith("left")
    upper = corner.startswith("upper")
    gap = renderer.points_to_pixels(4)  # clearance of a curve name beside the frame
    xs, ys = {0}, {0}
    for wall in walls:
        dx = wall.x1 + gap - box.x0 if left else wall.x0 - gap - box.x1
        dy = wall.y0 - gap - box.y1 if upper else wall.y1 + gap - box.y0
        if (dx > 0) == left and frame.x0 <= box.x0 + dx and box.x1 + dx <= frame.x1:
            xs.add(dx)
        if (dy < 0) == upper and frame.y0 <= box.y0 + dy and box.y1 + dy <= frame.y1:
            ys.add(dy)
    # A table can span multiple strips. Prefer a shift that puts their dividers between rows.
    dividers = [a.bbox.y0 for a in ax.child_axes if a.get_visible() and np.isclose(a.bbox.width, frame.width)
                and frame.y0 < a.bbox.y0 < frame.y1]
    rows = sorted({(m.box.y0, m.box.y1) for m in marks if m.artist in moving and isinstance(m.artist, Text)})
    for (_, low), (high, _) in zip(rows, rows[1:]):
        if low < high:
            for y in dividers:
                dy = y - (low + high) / 2
                if (dy < 0) == upper and frame.y0 <= box.y0 + dy and box.y1 + dy <= frame.y1:
                    ys.add(dy)
    cuts = {dy: sum(b + dy < y < t + dy for b, t in rows for y in dividers) for dy in ys}
    trials = [(cuts[y], x * x + y * y, x, y) for x in xs for y in ys if x or y]
    for _, _, dx, dy in sorted(trials):
        target = box.translated(dx, dy)
        if not (frame.contains(*target.p0) and frame.contains(*target.p1)):
            continue
        if ((target.x0 + target.x1 < frame.x0 + frame.x1) != left or
                (target.y0 + target.y1 > frame.y0 + frame.y1) != upper):
            continue
        padded = target.padded(gap - 1e-6)
        if any(padded.overlaps(w) for w in walls):
            continue
        return dx, dy


def _move_corner(scenes, marks, pair, moved, renderer):
    """Move a complete corner stack or an automatic legend. Explicit legend locations remain fixed."""
    from .names import fixed_legend

    for scene in scenes:
        for (name, corner), stack in scene.texts._corner_stacks.items():
            cells = {a for first in stack for a in scene.texts._corner_rows.get(first, [first])}
            frames = {scene.texts._corner_frames[a] for a in stack if a in scene.texts._corner_frames}
            block = cells | frames
            if not block.isdisjoint(moved) or sum(m.artist in block for m in pair) != 1:
                continue
            if shift := _slide(scene.axes[name], corner, marks, block, renderer):
                dx, dy = np.array(shift) / renderer.points_to_pixels(1)
                for a in cells:
                    a.xyann = a.xyann[0] + dx, a.xyann[1] + dy
                for patch in frames:
                    patch.set_xy(np.array(patch.get_xy()) + np.array(shift) / patch.figure.bbox.size)
                moved.update(block)
                return True

        keys = [m.artist if isinstance(m.artist, Legend) else m.legend for m in pair]
        key = keys[0] or keys[1]
        if key is None or key in moved or all(keys) or key.axes not in scene.axes.values():
            continue
        if key is getattr(scene.texts, "event_legend", None):
            continue  # Keep the checked paths between event labels and anchors.
        if not getattr(scene, "spec", None) or not scene.spec.legend:
            continue
        corner = scene.spec.legend.get("loc")
        if corner not in CORNERS or fixed_legend(scene):
            continue
        if shift := _slide(scene.axes["main"], corner, marks, {key}, renderer):
            anchor = key.get_bbox_to_anchor().translated(*shift).transformed(key.axes.transAxes.inverted())
            key.set_bbox_to_anchor(anchor.bounds)
            moved.add(key)
            return True
    return False


def _check_canvas(mark, width, height, dpi):
    if point := _outside(mark, width, height):
        raise PlotFailed(f"text outside canvas at {dpi:g} dpi {point} px: {mark.name}")


def _contacts(marks, fig):
    """Sweep marks sorted by their leftmost pixel."""
    width, height = map(int, fig.bbox.size)
    active = []
    for mark in marks:
        _check_canvas(mark, width, height, fig.dpi)
        active = [a for a in active if a.bounds[0] + a.bounds[2] > mark.bounds[0]]
        for other in active:
            if point := _contact(mark, other):
                yield mark, other, point
        active.append(mark)


def _signature(mark):
    artist = mark.artist
    anchor = (tuple(artist.xy), tuple(artist.xyann)) if isinstance(artist, Annotation) else ()
    return artist, tuple(mark.box.extents), anchor


def _check(scenes, fig, moved, fixed=()):
    renderer = fig.canvas.get_renderer()
    marks = sorted(_marks(scenes, fig, renderer), key=lambda a: a.bounds[0])
    remaining = set(fixed)
    for mark, other, point in _contacts(marks, fig):
        if remaining:
            pair = _signature(mark), _signature(other)
            if pair in remaining:
                remaining.remove(pair)
                continue
        if moved is not None and _move_corner(scenes, marks, (mark, other), moved, renderer):
            return None
        raise _TextCollision(fig.dpi, point, mark, other)
    if remaining:
        raise PlotFailed("a fixed text contact changed during placement")
    return marks


def _legend_pad(legend, dpi):
    """Include the half-stroke beyond a legend's border and the antialiased edge."""
    frame = legend.get_frame()
    return 1 + (frame.get_linewidth() * dpi / 144 if frame.get_visible() else 0)


def _legend_shifts(frame, box, gap, refine=False):
    """Keep the checked position and original grid first. Subdivide only when neither works at both dpi."""
    if not refine:
        yield np.zeros(2), None
    low, high = (frame.p0 + gap - box.p0) / frame.size, (frame.p1 - gap - box.p1) / frame.size
    if np.any(high < low):
        return
    if refine:
        # Split each interval in four and skip the 9 by 9 positions already tried.
        points = ((i / 32, 1 - j / 32) for j, i in product(range(33), repeat=2) if i % 4 or j % 4)
    else:
        steps = (0, 1, .5, .25, .75, .125, .875, .375, .625)
        points = ((steps[i], steps[j]) for i, j in sorted(product(range(len(steps)), repeat=2), key=max))
    for u, v in points:
        corner = ("upper " if v >= 0.5 else "lower ") + ("left" if u < 0.5 else "right")
        yield low + (high - low) * (u, v), corner


def _clear_legend_shifts(scene, key, fig, marks, shifts, refine=False):
    """Filter displacements in axes fractions against actual strokes and the reserved text fields at this dpi."""
    frame = scene.axes["main"].bbox
    box = next(m.box for m in marks if m.artist is key)
    if shifts is None:
        shifts = _legend_shifts(frame, box, 4 * fig.dpi / 72, refine)
    box = box.padded(_legend_pad(key, fig.dpi))
    walls, insets = [], []
    events = set(scene.texts.artists("event texts"))
    for mark in marks:
        a = mark.artist
        if a is key or mark.legend is key:
            continue
        # Preserve the physical gap of stacked labels and direction words as well as overhanging glyphs.
        wall = Bbox.union([Bbox.from_bounds(*mark.bounds), mark.box.padded(STACK_GAP_PT * fig.dpi / 72)])
        if a in events and isinstance(a, Annotation) and a.xycoords == "data":
            wall.update_from_data_xy([a.axes.transData.transform(a.xy)], ignore=False)
        walls.append(wall)

    canvas = RendererAgg(*fig.bbox.size, fig.dpi)
    for name, ax in scene.axes.items():
        if not ax.get_visible():
            continue
        if name in ("inset", "inset-other", "zoom-fragment"):
            insets.append(ax.bbox)
        insets.extend(child.bbox for child in ax.child_axes if child not in scene.axes.values()
                      and child.get_visible() and child.patch.get_visible())
        # Include every strip and twin, markers and direction leaders, even on a separate axes from the legend.
        for line in ax.lines:
            if line.get_visible():
                line.draw(canvas)
        for a in ax.texts:
            if getattr(a, "arrow_patch", None) is not None and a.get_visible():
                a.draw(canvas)
    ink = np.asarray(canvas.buffer_rgba())[::-1, :, 3]
    allowed = []
    for shift, corner in shifts:
        target = box.translated(*(shift * frame.size))
        # The original position already passed the exact glyph check. Allow its existing clearances.
        if corner is not None and (not frame.contains(*target.p0) or not frame.contains(*target.p1)):
            continue
        x, y = np.floor(target.p0).astype(int)
        r, t = np.ceil(target.p1).astype(int)
        if ink[max(0, y):t, max(0, x):r].any() or any(target.overlaps(b) for b in insets):
            continue
        if corner is None or not any(target.overlaps(wall) for wall in walls):
            allowed.append((shift, corner))
    return allowed


def _trial_marks(scenes, fig, fixed):
    if fixed:
        return _check(scenes, fig, None, fixed[fig.dpi])
    return _check(scenes, fig, None)


def _recheck(scenes, fig, checks):
    for density in checks:
        fig.set_dpi(density)
        checks[density] = _trial_marks(scenes, fig, getattr(checks, "fixed", None))


def _place_legends(scenes, fig, checks):
    """Move only opt-in automatic legends. If no place is clear at both resolutions, retain the readable layout."""
    from .names import auto_legend, the_legend

    for scene in scenes:
        if scene.panel in getattr(checks, "blocked", ()) or not auto_legend(scene):
            continue
        key = the_legend(scene.axes)
        if (key is None or key is getattr(scene.texts, "event_legend", None)
                or not all(any(m.artist is key for m in marks) for marks in checks.values())):
            continue
        for refine in (False, True):
            shifts = None
            for density, marks in checks.items():
                fig.set_dpi(density)
                if shifts is None or shifts:
                    shifts = _clear_legend_shifts(scene, key, fig, marks, shifts, refine)
            if shifts:
                break
        if shifts and shifts[0][1] is not None:
            shift, corner = shifts[0]
            original = key.get_bbox_to_anchor()
            anchor = original.transformed(key.axes.transAxes.inverted())
            key.set_bbox_to_anchor(anchor.translated(*shift).bounds)
            try:
                _recheck(scenes, fig, checks)
            except PlotFailed:
                key.set_bbox_to_anchor(None if original is key.axes.bbox else anchor.bounds)
                _recheck(scenes, fig, checks)
            else:
                # As for an explicit inside position, reserve the nearest corner after the axes are released.
                old = scene.spec.legend.get("loc")
                if not scene.texts._corner_stacks.get(("main", old)):
                    scene.spec.corners_taken.discard(old)
                scene.spec.corners_taken.add(corner)
                scene.layout["corner"] = corner


def _event_moves(scenes, fig, checks):
    """Try one outward move within a font size, only from the original offset of items 79–82."""
    registered = {a: s.texts for s in scenes if s.panel not in getattr(checks, "blocked", ())
                  and getattr(s.texts, "event_anchors", None)
                  for a in s.texts.artists("event texts") if isinstance(a, Annotation) and a.xycoords == "data"}
    if not registered:
        return {}
    from .event_texts import ANCHOR_GAP_PT

    checks = {density: {m.artist: m for m in group} for density, group in checks.items()}
    dpi = fig.dpi  # the last check was at export resolution
    labels = [a for a in registered if all(a in group for group in checks.values())]
    candidates = [i for i, a in enumerate(labels) if a.get_bbox_patch() is None and a.get_alpha() != 0
                  and a.anncoords == "offset points" and abs(a.xyann[1]) == ANCHOR_GAP_PT]
    if not candidates:
        return {}

    # Reuse the checked boxes at both densities, including direction words, legends and inset numbers.
    bounds = np.array([[group[a].box.extents * (dpi / density) for a in labels]
                       for density, group in checks.items()])
    centers = (bounds[:, :, :2] + bounds[:, :, 2:]) / 2
    boxes = np.column_stack((bounds.min(axis=0)[:, :2], bounds.max(axis=0)[:, 2:]))
    moving = set(labels)
    walls = [m.box.extents * (dpi / density) for density, group in checks.items()
             for a, m in group.items() if a not in moving]
    canvas = RendererAgg(*fig.bbox.size, dpi)
    renderer = fig.canvas.get_renderer()
    for scene in scenes:
        for name, ax in scene.axes.items():
            if not ax.get_visible():
                continue
            if name in ("inset", "inset-other", "zoom-fragment"):
                walls.append(ax.bbox.extents)
            walls.extend(child.bbox.extents for child in ax.child_axes
                         if child not in scene.axes.values() and child.get_visible() and child.patch.get_visible())
            for a in ax.texts:
                if getattr(a, "arrow_patch", None) is not None and a.get_visible():
                    walls.append(a.get_window_extent(renderer).padded(dpi / 72).extents)
            for line in ax.lines:  # includes the drawn markers and leaders
                if line.get_visible():
                    line.draw(canvas)
                    if line.get_transform() is fig.transFigure:  # keep the whole box off direction leaders
                        walls.append(line.get_window_extent(renderer).padded(line.get_linewidth() * dpi / 144).extents)
    curves = np.asarray(canvas.buffer_rgba())[::-1, :, 3]
    height, width = curves.shape
    anchors = np.array([a.axes.transData.transform(a.xy) for a in labels])
    gap = STACK_GAP_PT * dpi / 72
    moves = {}
    obstacles = [*boxes, *walls]
    for i in candidates:
        a = labels[i]
        mark = checks[dpi][a]
        x, y, w, h = mark.bounds
        if x < 0 or y < 0 or x + w > width or y + h > height:
            continue
        ink = mark.masks[0]
        if not ((ink >= 128) & (curves[y:y+h, x:x+w] >= 128)).any():
            continue
        left, low, right, high = boxes[i]
        # Direction words also need their 2 pt clearance beside the label.
        near = [(b, t) for j, (l, b, r, t) in enumerate(obstacles)
                if j != i and l <= right + gap and left <= r + gap]
        key = getattr(registered[a], "event_legend", None)
        if key is not None:
            # Keep the 4 pt clearance used for this panel's slide. The step loop adds the usual stack gap.
            for density, group in checks.items():
                if key not in group:
                    continue
                pad = _legend_pad(key, density) + (4 - STACK_GAP_PT) * density / 72
                l, b, r, t = group[key].box.padded(pad).extents * (dpi / density)
                if l < right + gap - 1e-6 and left < r + gap - 1e-6:
                    near.append((b, t))
        rows, cols = np.nonzero(ink)
        direction = 1 if a.xyann[1] > 0 else -1
        for step in range(1, int(a.get_fontsize() * dpi / 72) + 1):
            dy = direction * step
            if y + dy < 0 or y + h + dy > height or low + dy < a.axes.bbox.y0 or high + dy > a.axes.bbox.y1:
                break
            if any(low + dy < t + gap and high + dy > b - gap for b, t in near):
                break
            if curves[y + dy + rows, x + cols].any():
                continue
            distance = ((anchors - centers[:, i, None] - [0, dy]) ** 2).sum(axis=2)
            if np.any(distance < distance[:, i, None]):
                continue
            boxes[i, [1, 3]] += dy
            moves[a] = registered[a], a.xyann, dy * 72 / dpi
            break
    return moves


class _CheckedViews(dict):
    """Keep the other panels eligible for placement after an unresolved collision."""

    def __init__(self, densities):
        super().__init__(dict.fromkeys(densities))
        self.fixed = {}
        self.blocked = set()

    def contacts(self, scenes, fig):
        """Refresh both views, including cut glyphs beyond the first contact."""
        hits = []
        for density in self:
            fig.set_dpi(density)
            renderer = fig.canvas.get_renderer()
            self[density] = sorted(_marks(scenes, fig, renderer), key=lambda a: a.bounds[0])
            hits.extend((density, a, b, point) for a, b, point in _contacts(self[density], fig))
        return hits

    def freeze(self, hits, trial=None):
        """Only contacts wholly inside the trial panel may change. Cross-panel contacts stay fixed."""
        self.fixed = {density: set() for density in self}
        self.blocked.clear()
        for density, a, b, _ in hits:
            if a.panel == b.panel == trial:
                continue
            self.fixed[density].add((_signature(a), _signature(b)))
            self.blocked.update((a.panel, b.panel))


def _checked_marks(scenes, fig, dpi):
    """Try corner slides first, then repair only the endpoint stacks involved in a remaining collision."""
    from .placement import repair_endpoints

    old = fig.dpi
    moved = set()
    checks = _CheckedViews((old, dpi))
    try:
        while True:
            for density in checks:
                fig.set_dpi(density)
                checks[density] = _check(scenes, fig, moved)
                if checks[density] is None:
                    break  # after moving a block, verify both resolutions again
            else:
                return checks
    except _TextCollision:
        hits = checks.contacts(scenes, fig)
        involved = {m.artist for _, a, b, _ in hits for m in (a, b)}
        fig.set_dpi(old)
        if repair_endpoints(scenes, fig, dpi, checks, involved):
            fig.set_dpi(dpi)  # _event_moves uses export pixels
            return checks
        # A fixed overlap on another panel can veto an otherwise valid endpoint repair.
        panels = {m.panel for _, a, b, _ in hits for m in (a, b)}
        if len(panels) > 1:
            for panel in sorted(panels):
                checks.freeze(hits, trial=panel)
                if panel in checks.blocked:
                    continue
                local = {m.artist for _, a, b, _ in hits for m in (a, b) if m.panel == panel}
                if repair_endpoints(scenes, fig, dpi, checks, local):
                    # The trial rechecked the entire figure and left every other pair unchanged.
                    hits = [hit for hit in hits if hit[1].panel != panel]
        hits = checks.contacts(scenes, fig)
        checks.freeze(hits)
        if hits:
            density, a, b, point = hits[0]
            exc = _TextCollision(density, point, a, b)
            owner = next((s for s in scenes if s.panel == exc.panel), scenes[0])
            layout_issue(owner, "text-collision", str(exc), rule=exc.rule)
        return checks


def check_readability(scenes, fig, dpi):
    """Check all panels together at the layout and output resolutions after the final style pass."""
    from .placement import place_labels

    old = fig.dpi
    try:
        checks = _checked_marks(scenes, fig, dpi)
        if all(s.panel in checks.blocked for s in scenes):
            return
        _place_legends(scenes, fig, checks)
        moves = _event_moves(scenes, fig, checks)
        if moves:
            for a, (_, (x, y), shift) in moves.items():
                a.xyann = x, y + shift
            try:
                _recheck(scenes, fig, checks)
            except PlotFailed:
                for a, (_, pos, _) in moves.items():
                    a.xyann = pos
                _recheck(scenes, fig, checks)
            else:
                for a, (texts, _, shift) in moves.items():
                    texts._event_shifts[a] = texts._event_shifts.get(a, 0) + shift
    finally:
        fig.set_dpi(old)
    place_labels(scenes, fig, dpi, checks)
