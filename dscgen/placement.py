"""Fit labels to the finished drawing, keeping a checked layout to fall back on."""
from collections import defaultdict
from contextlib import contextmanager

import numpy as np
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.text import Annotation

from . import readability
from .mutators.name_place import NEAR_HEIGHTS, TOLERANCE_PX
from .mutators.rate_text import GAP_PT
from .scene import PlotFailed
from .texts import STACK_GAP_PT, is_drawn, text_box


def _axes(parents):
    for ax in parents:
        if ax.get_visible():
            yield ax
            yield from _axes(ax.child_axes)


class SceneLayout:
    """Share the two checked views and lazily rasterize their fixed obstacles once per figure."""

    def __init__(self, scenes, fig, dpi, checks=None):
        self._all_scenes, self.fig, self.dpi = scenes, fig, dpi
        self._fixed = getattr(checks, "fixed", None)
        self.scenes = [s for s in scenes if s.panel not in checks.blocked] if self._fixed else scenes
        self.densities = tuple(dict.fromkeys((fig.dpi, dpi)))
        self._ink, self._obstacles = {}, {}
        self.marks = self._measure() if checks is None else {
            d: {m.artist: m for m in group} for d, group in checks.items()}

    @contextmanager
    def at(self, density):
        old = self.fig.dpi
        try:
            self.fig.set_dpi(density)
            yield self.fig.canvas.get_renderer()
        finally:
            self.fig.set_dpi(old)

    def _measure(self):
        marks = {}
        for d in self.densities:
            with self.at(d):
                group = readability._trial_marks(self._all_scenes, self.fig, self._fixed)
                marks[d] = {m.artist: m for m in group}
        return marks

    def try_move(self, artists, apply, undo, valid):
        """Accept only a visible, checked move. Unexpected failures propagate after restoring the drawing."""
        moving = set(artists)
        old = self.fig.dpi
        accepted = False
        try:
            apply()
            measured = self._measure()
            if any(not moving.issubset(view) for view in measured.values()):
                return False
            self.marks = measured
            accepted = bool(valid(self))
            return accepted
        except PlotFailed:
            return False
        finally:
            self.fig.set_dpi(old)
            if not accepted:
                undo()
                self.marks = self._measure()

    def _rasterize(self, density):
        # These layers contain no moving artists. A table frame moves with its cells.
        frames = {p for scene in self.scenes for p in scene.texts._corner_frames.values()}
        with self.at(density) as renderer:
            layer = RendererAgg(*self.fig.bbox.size, density)
            axes = list(_axes(self.fig.axes))
            for ax in axes:
                for line in ax.lines:
                    if line.get_visible():
                        line.draw(layer)
            alpha = np.asarray(layer.buffer_rgba())[::-1, :, 3]
            self._ink[density] = alpha > 0
            for ax in axes:
                if ax.axison:
                    if ax.get_frame_on():
                        for spine in ax.spines.values():
                            spine.draw(layer)
                    for axis in (ax.xaxis, ax.yaxis):
                        if axis.get_visible():
                            for tick in axis._update_ticks():
                                if tick.get_visible():
                                    tick.tick1line.draw(layer)
                                    tick.tick2line.draw(layer)
                for patch in ax.patches:
                    if patch not in frames:
                        patch.draw(layer)
                for a in ax.texts:
                    if (getattr(a, "arrow_patch", None) is not None and a.get_visible()
                            and is_drawn(a.get_window_extent(renderer))):
                        a.arrow_patch.draw(layer)
            self._obstacles[density] = alpha > 0

    def ink(self, density):
        """Line and marker coverage in bottom-up pixel rows, excluding grid and axes."""
        if density not in self._ink:
            self._rasterize(density)
        return self._ink[density]

    def obstacles(self, density):
        """Add the visible ticks, spines, arrows and fixed patches to the line and marker layer."""
        if density not in self._obstacles:
            self._rasterize(density)
        return self._obstacles[density]


def _anchor(a):
    return a.axes.transData.transform(a.xy)[1]


def _groups(layout):
    """Names and rates at the same end share a stack, including twins but not separate strips."""
    for scene in layout.scenes:
        run = scene.runs.get("name-place")
        rates = getattr(scene.texts, "rate_labels", [])
        labels = list(rates)
        if (run and run.values.get("place") in (["start"], ["end"], ["letters"])
                or getattr(scene.spec, "names", None) in ("start", "end")):
            labels.extend(a for a in scene.texts.artists("curve names") if isinstance(a, Annotation))
        groups = defaultdict(list)
        for a in labels:
            if a.get_alpha() != 0 and all(a in view for view in layout.marks.values()):
                groups[a.get_ha(), tuple(a.axes.bbox.extents)].append(a)
        marks = layout.marks[layout.densities[0]]
        for group in groups.values():
            # Preserve the order of the two texts already sharing one anchor.
            group.sort(key=lambda a: (_anchor(a), marks[a].box.y0))
            yield group, rates


def _hits(a, box, layer, renderer, *, glyphs_only=False):
    """Use the inspector's overhang allowance and the actual glyphs at this subpixel offset."""
    if a.get_fontstyle() == "normal":
        box = box.padded(renderer.points_to_pixels(a.get_fontsize()) / 3)
    mark = readability._Mark(0, "", a, box)
    x, y, w, h = mark.bounds
    low, left = max(0, y), max(0, x)
    top, right = min(y + h, layer.shape[0]), min(x + w, layer.shape[1])
    if low >= top or left >= right:
        return False
    tile = layer[low:top, left:right]
    if not tile.any():
        return False
    text_box(a, renderer)  # refresh the annotation transform and backing at this dpi
    # Match the inspector when identifying conflicts. Also clear the backing at a new position.
    masks = mark.masks[:1] if glyphs_only else mark.masks
    return any(mask is not None and (tile & (mask[low-y:top-y, left-x:right-x] > 0)).any()
               for mask in masks)


def _slots(layout, group, rates, slots, density, renderer, *, repair=False):
    """Intersect the two grids in points. Keep x, frame, proximity and the nearest endpoint on this side."""
    marks, layer = layout.marks[density], layout.obstacles(density)
    points = [_anchor(a) for a in group]
    walls = [m.box for a, m in marks.items() if a not in group]
    walls.extend(child.bbox for ax in _axes(layout.fig.axes) for child in ax.child_axes
                 if child.get_visible() and child.patch.get_visible() and all(a.axes is not child for a in group))
    unit = density / 72
    for a, point in zip(group, points):
        frame, box = a.axes.bbox.padded(TOLERANCE_PX), marks[a].box
        nearby = [wall for wall in walls if wall.x0 < box.x1 and wall.x1 > box.x0]
        original = a.xyann
        try:
            for dy in list(slots[a]):
                b = box.translated(0, dy * unit)
                center = (b.y0 + b.y1) / 2
                distance = max(b.y0 - point, point - b.y1)
                gap = GAP_PT if a in rates else STACK_GAP_PT
                # The epsilon only absorbs arithmetic roundoff when comparing equal distances.
                if (not frame.contains(*b.p0) or not frame.contains(*b.p1)
                        or distance > NEAR_HEIGHTS * b.height or (dy or repair) and distance < gap * unit - 1e-8
                        or min(abs(center - v) for v in points) + 1e-8 < abs(center - point)
                        or any(b.overlaps(wall) for wall in nearby)):
                    del slots[a][dy]
                    continue
                a.xyann = original[0], original[1] + dy
                # During a text repair an unchanged neighbour may keep its existing stroke contact.
                # The normal placement pass will still try to clear it once the text fits.
                if (dy or not repair) and _hits(a, b, layer, renderer):
                    del slots[a][dy]
                else:
                    slots[a][dy].append((b.y0 / unit, b.y1 / unit))
        finally:
            a.xyann = original


def _choose(group, slots):
    """Minimum total absolute displacement with a full stack gap at each dpi, ties in anchor order."""
    paths = [(0, (), ())]
    for a in group:
        new = []
        for dy, boxes in slots[a].items():
            # Retain only the cheapest prefix reaching a given height, not the Cartesian product.
            best = min(((cost, path) for cost, path, previous in paths
                        if all(high + STACK_GAP_PT <= low + 1e-8
                               for (_, high), (low, _) in zip(previous, boxes))), default=None)
            if best is not None:
                new.append((best[0] + abs(dy), best[1] + (dy,), boxes))
        paths = new
    return min(paths)[1] if paths else None


def _endpoint_shifts(layout, groups, *, repair=False):
    trials = [(g, rates, {a: {dy: [] for dy in range(-60, 61)} for a in g}) for g, rates in groups]
    if not trials:
        return {}
    for d in layout.densities:
        with layout.at(d) as renderer:
            for group, rates, slots in trials:
                _slots(layout, group, rates, slots, d, renderer, repair=repair)
    shifts = {}
    for group, _, slots in trials:
        path = _choose(group, slots)
        if path:
            shifts.update((a, dy) for a, dy in zip(group, path) if dy)
    return shifts


def _endpoints_clear(layout, shifts):
    for d in layout.densities:
        with layout.at(d) as renderer:
            if any(a not in layout.marks[d] or _hits(a, layout.marks[d][a].box, layout.obstacles(d), renderer)
                   for a in shifts):
                return False
    return True


def repair_endpoints(scenes, fig, dpi, checks, involved):
    """Try only the affected stacks. Unlike try_move, rollback must allow the original text collision."""
    layout = SceneLayout(scenes, fig, dpi, checks)
    groups = [(g, rates) for g, rates in _groups(layout) if not involved.isdisjoint(g)]
    shifts = _endpoint_shifts(layout, groups, repair=True)
    if not shifts:
        return False
    before = {a: a.xyann for a in shifts}
    accepted = False
    try:
        for a, (x, y) in before.items():
            a.xyann = x, y + shifts[a]
        layout.marks = layout._measure()
        if _endpoints_clear(layout, shifts):
            checks.update({d: list(view.values()) for d, view in layout.marks.items()})
            accepted = True
        return accepted
    except readability._TextCollision:
        return False
    finally:
        if not accepted:
            for a, pos in before.items():
                a.xyann = pos


def _place_endpoints(layout):
    groups = list(_groups(layout))
    if not groups:
        return
    # Avoid searching or moving clean groups. Batch all independent strips into one final hard check.
    touched = set()
    for d in layout.densities:
        with layout.at(d) as renderer:
            for group, _ in groups:
                if any(_hits(a, layout.marks[d][a].box, layout.obstacles(d), renderer, glyphs_only=True)
                       for a in group):
                    touched.add(group[0])
    shifts = _endpoint_shifts(layout, [(g, rates) for g, rates in groups if g[0] in touched])
    if not shifts:
        return
    before = {a: a.xyann for a in shifts}

    def apply():
        for a, (x, y) in before.items():
            a.xyann = x, y + shifts[a]

    def undo():
        for a, pos in before.items():
            a.xyann = pos

    layout.try_move(shifts, apply, undo, lambda view: _endpoints_clear(view, shifts))


def place_labels(scenes, fig, dpi, checks):
    from .placement_blocks import place_blocks
    from .placement_events import place_events

    layout = SceneLayout(scenes, fig, dpi, checks)
    place_blocks(layout)
    place_events(layout)
    _place_endpoints(layout)
