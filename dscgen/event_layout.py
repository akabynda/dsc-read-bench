"""Fit event annotations vertically at their own point once all panels have their final size."""
from copy import copy
from itertools import combinations

import numpy as np
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.patches import FancyArrowPatch
from matplotlib.text import Text
from matplotlib.transforms import Bbox

from .layout_quality import layout_issue
from .names import fixed_legend
from .readability import _Mark, _axis_labels, _legend_pad, _slide
from .texts import CORNERS, STACK_GAP_PT, is_drawn, text_box


def _boxes(fig, dpi, labels):
    """Enclose both the layout and the saved glyphs, in layout pixels."""
    old = fig.dpi
    try:
        boxes = []
        for density in dict.fromkeys((old, dpi)):
            fig.set_dpi(density)
            renderer = fig.canvas.get_renderer()
            boxes.append(np.array([text_box(a, renderer).extents for a in labels]) * (old / density))
        return np.column_stack((np.min(boxes, axis=0)[:, :2], np.max(boxes, axis=0)[:, 2:]))
    finally:
        fig.set_dpi(old)


def _fits(boxes, frame, gap, obstacles):
    left, low, right, high = boxes.T
    if (left.min() < frame[0] or low.min() < frame[1] or right.max() > frame[2] or high.max() > frame[3]):
        return False
    for x, y, r, t in obstacles:
        if np.any((left < r) & (right > x) & (low < t) & (high > y)):
            return False
    # Ignore subpixel roundoff from converting point offsets back to display coordinates.
    overlaps = (left[:, None] < right) & (low[:, None] < high + gap - 1e-7)
    return not np.triu(overlaps & overlaps.T, 1).any()


def inset_labels(inset):
    """The numbers, offsets and titles drawn outside the inset's frame."""
    if not inset.axison:
        return
    for axis in (inset.xaxis, inset.yaxis):
        if not axis.get_visible():
            continue
        for label in (axis.label, axis.offsetText):
            if label.get_visible() and label.get_text():
                yield label
        for tick in axis._update_ticks():
            if tick.get_visible():
                for label in (tick.label1, tick.label2):
                    if label.get_visible() and label.get_text():
                        yield label


def legend_texts(scene):
    """Reserve each whole legend. Its child texts can still carry offsets from the previous dpi."""
    moved = getattr(scene.texts, "event_legend", None)
    return {text for ax in scene.axes.values() if (legend := ax.get_legend()) is not None
            for text in (legend.findobj(Text) if legend is moved else legend.get_texts())}


def _legend_box(legend, renderer):
    return legend.get_window_extent(renderer).padded(_legend_pad(legend, renderer.dpi))


def _arrow_probe(a):
    """Keep the live annotation and patch at their original positions and scale."""
    probe = copy(a)
    probe.stale_callback = None
    probe.arrow_patch = FancyArrowPatch((0, 0), (0, 0), **a.arrowprops)
    probe.arrow_patch.set_linewidth(a.arrow_patch.get_linewidth())
    return probe


def _arrow_extents(probes, dpi, *, tip_transform=None):
    """Matplotlib scales arrowheads only on draw. Measure on a separate, tiny canvas."""
    if not probes:
        return
    renderer = RendererAgg(1, 1, dpi)
    for a in probes:
        a.draw(renderer)
        box = a.get_window_extent(renderer)
        if is_drawn(box):
            # Item 84 uses the same transform for both ends, including the offset above a curve.
            transform = a.get_transform() if tip_transform is None else tip_transform
            box.update_from_data_xy([transform.transform(a.xy)], ignore=False)
            yield box.padded(1 + a.arrow_patch.get_linewidth() * dpi / 144)


def _arrow_boxes(scene, ax, renderer):
    """Item 83 uses data at the tip and an offset in points at the tail, even for a plain line."""
    probes = [_arrow_probe(a) for a in ax.texts if getattr(a, "arrow_patch", None) is not None
              and a.get_visible() and scene.texts.owner(a)[1] is not None]
    yield from _arrow_extents(probes, renderer.dpi, tip_transform=ax.transData)


def fixed_boxes(scene, fig, *, legend_boxes=None, moving=()):
    """Direction words are fitted later against the final event labels. All other marks stay put."""
    skip = legend_texts(scene) | {a for c in scene.curves for line in c.lines for a in line.direction_marks}
    skip.update(moving)
    old = fig.dpi
    obstacles = []
    try:
        for dpi in dict.fromkeys((old, scene.panels[0].spec.dpi)):
            fig.set_dpi(dpi)
            renderer = fig.canvas.get_renderer()
            for name, ax in scene.axes.items():
                if not ax.get_visible():
                    continue
                legend = ax.get_legend()
                if legend is not None and legend.get_visible():
                    box = _legend_box(legend, renderer).extents * (old / dpi)
                    if legend_boxes is None:
                        obstacles.append(box)
                    else:
                        legend_boxes.append(Bbox.from_extents(*box))
                        skip.update(legend.findobj(Text))  # Include the heading and any letter samples.
                if moving or legend_boxes is not None:
                    obstacles.extend(b.extents * (old / dpi) for b in _arrow_boxes(scene, ax, renderer))
                    obstacles.extend(p.get_window_extent(renderer).extents * (old / dpi)
                                     for p in scene.texts._corner_frames.values() if p not in moving and p.get_visible())
                if name in ("inset", "inset-other", "zoom-fragment"):
                    ax.get_tightbbox(renderer)
                    obstacles.append(ax.bbox.extents * (old / dpi))
                    obstacles.extend(text_box(a, renderer).extents * (old / dpi) for a in inset_labels(ax))
            for group in ("curve names", "corner texts", "other"):
                for a in scene.texts.artists(group):
                    if (a not in skip and a.get_visible() and a.get_text() and a.axes is not None
                            and is_drawn(a.get_window_extent(renderer))):
                        obstacles.append(text_box(a, renderer).extents * (old / dpi))
    finally:
        fig.set_dpi(old)
    return obstacles


def _place(boxes, owners, anchors, up, frame, gap, blocked, budget=10000):
    """Try different orders of the event stacks. Never move a label across its anchor or its own earlier texts."""
    left, low, right, high = boxes.T
    height = high - low
    if left.min() < frame[0] or right.max() > frame[2]:
        return None
    # All labels crossing a given x need disjoint vertical intervals there.
    sections = (left[:, None] <= left) & (right[:, None] > left)
    if np.max((height + gap) @ sections - gap) > frame[3] - frame[1]:
        return None
    # Each box must have at least one reachable interval, even before its neighbours are inserted.
    blocked = [sorted(walls) for walls in blocked]
    for i, walls in enumerate(blocked):
        y = low[i] if up[i] else frame[1]
        for b, t in walls:
            if y < t + gap and y + height[i] + gap > b:
                y = t + gap
        if y + height[i] > (frame[3] if up[i] else high[i]) + 1e-8:
            return None
    groups = {}
    for i, owner in enumerate(owners):
        groups.setdefault(owner, []).append(i)
    first = [g[0] for g in groups.values()]
    overlap = (left[:, None] < right) & (right[:, None] > left)
    near = [np.flatnonzero(row).tolist() for row in overlap]

    def try_order(order):
        done = {}
        for owner in order:
            for k, i in enumerate(groups[owner]):
                b, h = low[i], height[i]
                if k:
                    prev, end = done[groups[owner][k - 1]]
                    b = max(b, end + gap) if up[i] else min(b, prev - gap - h)
                other = blocked[i] + [done[j] for j in near[i] if j in done]
                for y, t in sorted(other, reverse=not up[i]):
                    if b < t + gap and b + h + gap > y:
                        b = t + gap if up[i] else y - gap - h
                if b < frame[1] or b + h > frame[3]:
                    return None
                done[i] = b, b + h
        return np.array([done[i][0] for i in range(len(low))]) - low

    def score(shift):
        # Prefer labels close to their own event, particularly when another event is nearby.
        xy = np.column_stack(((left + right) / 2, (low + high) / 2 + shift))
        distance = np.sum((xy[:, None, :] - anchors[first]) ** 2, axis=2)
        own = np.sum((xy - anchors) ** 2, axis=1)
        return np.count_nonzero(distance.min(axis=1) < own), np.abs(shift).sum()

    orders = [list(groups), list(reversed(groups))]
    for values in (left, low, np.where(up, low, -high), overlap.sum(axis=1)):
        order = sorted(groups, key=lambda g: values[groups[g][0]])
        orders.extend((order, order[::-1]))
    chosen = min((s for order in orders if (s := try_order(order)) is not None), key=score, default=None)
    if chosen is not None:
        return chosen
    if budget == 0:
        return None
    if _column_overflow(sections, low, height, up, frame, gap, blocked):
        return None
    return _vertical_order(low, height, up, frame, gap, near, blocked, owners, budget)


def _column_overflow(sections, low, height, up, frame, gap, blocked):
    """Prove a column too tall for the space above or below a required edge, in layout pixels."""
    floor = np.where(up, low, frame[1]).tolist()
    ceiling = np.where(up, frame[3], low + height).tolist()
    # Bound one label at a time, even allowing it to touch a wall. Walls are sorted bottom first.
    for i, walls in enumerate(blocked):
        h = height[i]
        for b, t in walls:
            if floor[i] < t and floor[i] + h > b + 1e-7:
                floor[i] = t
        for b, t in reversed(walls):
            if ceiling[i] > b and ceiling[i] - h < t - 1e-7:
                ceiling[i] = b

    # Every prefix must fit in the largest available span in that prefix, at every x section.
    # Allow the _fits roundoff per gap and the _vertical_order tolerance at the edges.
    tolerance = 1e-7 * (len(height) + 2)
    for room in (frame[3] - np.asarray(floor), np.asarray(ceiling) - frame[1]):
        order = np.argsort(room)
        load = np.cumsum((height[order, None] + gap) * sections[order], axis=0)
        if np.any(load.max(axis=1) - gap > room[order] + tolerance):
            return True
    return False


def _vertical_order(low, height, up, frame, gap, near, blocked, owners, budget=10000):
    """Search bottom-to-top orders, preserving each stack. Only x-neighbours constrain an insertion."""
    n = len(low)
    floor = np.where(up, low, frame[1]).tolist()
    limit = np.where(up, frame[3] - height, low).tolist()
    h = height.tolist()
    if min(b - a for a, b in zip(floor, limit)) < 0:
        return None

    def layout(order):
        y = floor.copy()
        top = [frame[1]] * n
        error = 0
        for i in order:
            y[i] = max(y[i], max(map(top.__getitem__, near[i])))
            for b, t in blocked[i]:
                if y[i] < t + gap and y[i] + h[i] + gap > b:
                    y[i] = t + gap
            top[i] = y[i] + h[i] + gap
            error += max(0, y[i] - limit[i])
        return error, y

    # Keep every owner in stack order even when provisional offsets are identical or heights differ.
    rank = {owners[i]: low[i] for i in reversed(range(n))}
    order = sorted(range(n), key=lambda i: (up[i], rank[owners[i]], i if up[i] else -i))
    # Bound the number of placements for large panels independently of the random streams.
    rng = np.random.default_rng(42)
    while True:
        error, y = layout(order)
        if error <= 1e-8:
            # Bring downward labels back towards their anchor, starting with the highest.
            bottom = [frame[3] + gap] * n
            for i in reversed(order):
                if not up[i]:
                    y[i] = min(limit[i], min(map(bottom.__getitem__, near[i])) - gap - h[i])
                    for b, t in reversed(blocked[i]):
                        if y[i] < t + gap and y[i] + h[i] + gap > b:
                            y[i] = b - gap - h[i]
                bottom[i] = y[i]
            return y - low
        for i in rng.permutation(n).tolist():
            order.remove(i)
            best = None
            for pos in [0] + [k + 1 for k, j in enumerate(order) if j in near[i]]:
                if any(owners[i] == owners[j] and (k < pos) != ((j < i) == up[i])
                       for k, j in enumerate(order)):
                    continue
                trial = order[:pos] + [i] + order[pos:]
                option = layout(trial)[0], rng.random(), trial
                if best is None or option < best:
                    best = option
                budget -= 1
                if budget == 0:
                    if best[0] > 1e-8:
                        return None
                    break
            order = best[2]
            if best[0] <= 1e-8:
                break


def _fit_frame(scene, fig, frame, labels, obstacles, gap, restack, budget, measured, place_legend=None):
    """Rebuild the stack from its first offset after a change of spelling or rotation, preserving arrow clearance."""
    shifts = scene.texts._event_shifts
    owners = [scene.texts.owner_detail(a) for a in labels]
    if restack:
        starts = {}
        for a, owner in zip(labels, owners):
            x, y = a.xyann
            a.xyann = x, starts.setdefault(owner, y - shifts.pop(a, 0))
    dpi = scene.panels[0].spec.dpi
    if measured is None:
        boxes = _boxes(fig, dpi, labels)
    else:
        key = frame, fig.dpi, dpi, tuple((a, a.xyann, a.get_text(), a.get_rotation()) for a in labels)
        if key not in measured:
            measured[key] = _boxes(fig, dpi, labels)
        boxes = measured[key].copy()  # Shifts below must not change the stored extents.
    if _fits(boxes, frame, gap, obstacles):
        return place_legend is None or place_legend(labels, boxes)
    blocked = [[(y, top) for x, y, end, top in obstacles if l < end and x < r] for l, _, r, _ in boxes]
    boxes[:, [1, 3]] -= np.array([shifts.get(a, 0) for a in labels])[:, None] * fig.dpi / 72
    anchors = np.array([a.axes.transData.transform(a.xy) for a in labels])
    up = np.array([a.get_va() == "bottom" for a in labels])
    offsets = _place(boxes, owners, anchors, up, frame, gap, blocked, budget)
    if offsets is None:
        return False
    for a, offset in zip(labels, offsets):
        x, y = a.xyann
        dy = offset * 72 / fig.dpi
        a.xyann = x, y - shifts.get(a, 0) + dy
        shifts[a] = dy
    boxes = _boxes(fig, dpi, labels)
    return _fits(boxes, frame, gap, obstacles) and (place_legend is None or place_legend(labels, boxes))


def _alternatives(scene):
    """Try the drawn choices first, then the fewest changes, without consuming another random draw."""
    options = []
    style = getattr(scene.texts, "event_word_style", lambda artist, text: text)
    spellings = {}
    for run, key, targets in getattr(scene.texts, "event_options", ()):
        original, = run.values[key]
        alternate, = [v for v in run.settings[key] if v != original]
        if key != "rotation":
            for a, ev in targets:
                spellings[a, original] = a.get_text()
                spellings[a, alternate] = style(a, alternate)
        options.append((run, key, targets, original, alternate))
    for n in range(len(options) + 1):
        for changes in combinations(range(len(options)), n):
            for i, (_, key, targets, original, alternate) in enumerate(options):
                value = alternate if i in changes else original
                for a, ev in targets:
                    if key == "rotation":
                        a.set_rotation(90 if value == "vertical" else 0)
                    else:
                        a.set_text(spellings[a, value])
            yield [options[i] for i in changes]


def _record(changes):
    for run, key, targets, original, alternate in changes:
        run.record("layout_changes", dict(parameter=key, drawn=original, effective=alternate))
        run.values[key] = [alternate]
        if key != "rotation":
            for a, ev in targets:
                ev.info[run.mutator.key]["text"] = [alternate]


def _state(texts):
    labels = {a: (a.xyann, a.get_text(), a.get_rotation()) for a in texts.artists("event texts")}
    return labels, texts._event_shifts.copy()


def _restore(texts, state):
    initial, texts._event_shifts = state
    for artist, (xyann, text, rotation) in initial.items():
        artist.xyann = xyann
        artist.set_text(text)
        artist.set_rotation(rotation)


def _drawn_labels(scene, fig):
    renderer = fig.canvas.get_renderer()
    return [a for a in scene.texts.artists("event texts")
            if a.get_visible() and is_drawn(a.get_window_extent(renderer))]


def fit_formats(scene, fig, obstacles, *, measured=None, place_legend=None):
    """Commit a complete panel placement, or leave all labels as they were and report the failed search."""
    frames = {}
    for artist in _drawn_labels(scene, fig):
        frames.setdefault(tuple(artist.axes.bbox.extents), []).append(artist)
    if not frames:
        return
    initial = _state(scene.texts)
    if place_legend is not None:
        # Start at the original stack and arrow offsets, without provisional collision shifts.
        for a in next(iter(frames.values())):
            x, y = a.xyann
            a.xyann = x, y - scene.texts._event_shifts.pop(a, 0)
    gap = STACK_GAP_PT * fig.dpi / 72
    # Keep the original search intact. Share one additional search budget between all alternate formats.
    formats = 2 ** len(getattr(scene.texts, "event_options", ()))
    retry_budget = max(1, 10000 // max(1, formats - 1))
    for attempt, changes in enumerate(_alternatives(scene), 1):
        budget = retry_budget if changes else 10000
        if place_legend is not None:
            budget = 0  # Fast stack orders only. The original search already used its budget.
        for frame, labels in frames.items():
            if not _fit_frame(scene, fig, frame, labels, obstacles, gap, bool(changes), budget, measured, place_legend):
                break
        else:
            _record(changes)
            return
    _restore(scene.texts, initial)
    return len(labels), attempt


def _direction_boxes(scene, fig):
    """Reserve item 84's fixed arrows for the moving legend only. Words are fitted later."""
    arrows = []
    for curve in scene.curves:
        for line in curve.lines:
            for a in line.direction_marks:
                arrow = getattr(a, "arrow_patch", None)
                if arrow is not None and a.get_visible() and arrow.get_visible():
                    arrows.append(_arrow_probe(a))
    if not arrows:
        return
    old = fig.dpi
    try:
        for dpi in dict.fromkeys((old, scene.panels[0].spec.dpi)):
            fig.set_dpi(dpi)
            for box in _arrow_extents(arrows, dpi):
                yield Bbox.from_extents(*(box.extents * (old / dpi)))
    finally:
        fig.set_dpi(old)


def _legend_fits(fig, dpi, legend, corner, walls, paths):
    """Recheck the moved key at both densities, including each label's path back to its anchor."""
    old = fig.dpi
    gap = fig.canvas.get_renderer().points_to_pixels(4) - 1e-6  # Same clearance and roundoff as _slide.
    try:
        for density in dict.fromkeys((old, dpi)):
            fig.set_dpi(density)
            box = _legend_box(legend, fig.canvas.get_renderer())
            frame = legend.axes.bbox
            if not (frame.contains(*box.p0) and frame.contains(*box.p1)):
                return False
            if ((box.x0 + box.x1 < frame.x0 + frame.x1) != corner.endswith("left") or
                    (box.y0 + box.y1 > frame.y0 + frame.y1) != corner.startswith("upper")):
                return False
            key = Bbox.from_extents(*(box.extents * (old / density)))
            padded = key.padded(gap)
            if any(padded.overlaps(w) for w in walls) or any(key.fully_overlaps(p) for p in paths):
                return False
        return True
    finally:
        fig.set_dpi(old)


def _retry_legend(scene, fig):
    """After all fixed-key formats fail, try the automatic legend within its own corner on a single axes."""
    if set(scene.axes) != {"main"} or fixed_legend(scene):
        return False
    ax = scene.axes["main"]
    legend = ax.get_legend()
    corner = (scene.spec.legend or {}).get("loc")
    if (not ax.get_visible() or ax.child_axes or corner not in CORNERS
            or legend is None or not legend.get_visible() or legend.get_bbox_to_anchor() is not ax.bbox
            or any(a.axes is not ax for a in scene.texts.artists("event texts"))):
        return False
    legends = []
    obstacles = fixed_boxes(scene, fig, legend_boxes=legends)
    fixed = [Bbox.from_extents(*b) for b in obstacles]
    fixed.extend(_direction_boxes(scene, fig))
    key = _Mark(scene.panel, "main", legend, Bbox.union(legends))

    def place(labels, boxes):
        texts = [Bbox.from_extents(*b) for b in boxes]
        paths = [Bbox.union([b, Bbox.from_bounds(*ax.transData.transform(a.xy), 0, 0)])
                 for a, b in zip(labels, texts)]
        for reserved in (texts, paths):
            marks = [key] + [_Mark(scene.panel, "main", ax, b) for b in fixed + reserved]
            shift = _slide(ax, corner, marks, {legend}, fig.canvas.get_renderer())
            if shift is None:
                return False
            anchor = ax.bbox.translated(*shift).transformed(ax.transAxes.inverted())
            legend.set_bbox_to_anchor(anchor.bounds)
            accepted = False
            try:
                accepted = _legend_fits(fig, scene.panels[0].spec.dpi, legend, corner, fixed + texts, paths)
                if accepted:
                    scene.texts.event_legend = legend
                    return True
            finally:
                if not accepted:
                    legend.set_bbox_to_anchor(None)  # Restore the original live axes box.
        return False

    return fit_formats(scene, fig, obstacles, place_legend=place) is None


def _retry_table(scene, fig):
    """Slide one complete results table within its corner, leaving the drawn event stacks intact."""
    texts = scene.texts
    if not texts._corner_rows or set(scene.axes) != {"main"}:
        return False
    ax = scene.axes["main"]
    renderer = fig.canvas.get_renderer()
    labels = _drawn_labels(scene, fig)
    dpi = scene.panels[0].spec.dpi
    boxes = _boxes(fig, dpi, labels)
    gap = STACK_GAP_PT * fig.dpi / 72
    if ax.child_axes or not _fits(boxes, ax.bbox.extents, gap, []):
        return False
    paths = [Bbox.union([Bbox.from_extents(*b), Bbox.from_bounds(*ax.transData.transform(a.xy), 0, 0)])
             for a, b in zip(labels, boxes)]
    for (name, corner), stack in texts._corner_stacks.items():
        if len(stack) != 1 or stack[0] not in texts._corner_rows:
            continue
        first, = stack
        cells = texts._corner_rows[first]
        frame = texts._corner_frames.get(first)
        visible = [a for a in cells if a.get_visible() and a.get_text()]
        if not visible:
            continue
        parts = [Bbox.from_extents(*b) for b in _boxes(fig, dpi, visible)]
        if frame is not None:
            pad = max(1, fig.dpi / dpi) + frame.get_linewidth() * fig.dpi / 144
            parts.append(frame.get_window_extent(renderer).padded(pad))
        target = Bbox.union(parts)
        if not any(target.overlaps(Bbox.from_extents(*b)) for b in boxes):
            continue
        fixed = fixed_boxes(scene, fig, moving={*cells, frame})
        fixed.extend(b.extents for b in _direction_boxes(scene, fig))
        if not _fits(boxes, ax.bbox.extents, gap, fixed):
            continue
        walls = [Bbox.from_extents(*b) for b in fixed] + paths
        marks = [_Mark(scene.panel, name, first, target)] + [_Mark(scene.panel, name, ax, b) for b in walls]
        shift = _slide(ax, corner, marks, {first}, renderer)
        if shift is None:
            continue
        dx, dy = np.array(shift) * 72 / fig.dpi
        for cell in cells:
            x, y = cell.xyann
            cell.xyann = x + dx, y + dy
        if frame is not None:
            frame.set_xy(np.asarray(frame.get_xy()) + np.array(shift) / fig.bbox.size)
        return True
    return False


def _axis_boxes(scene, fig):
    """Measure the text outside the axes that an overflowing stack might reach."""
    old = fig.dpi
    try:
        for dpi in dict.fromkeys((old, scene.panels[0].spec.dpi)):
            fig.set_dpi(dpi)
            renderer = fig.canvas.get_renderer()
            for ax in scene.axes.values():
                if ax.get_visible():
                    ax._update_title_position(renderer)
                    for a in (ax.title, *_axis_labels(ax, renderer)):
                        if a.get_visible() and a.get_text():
                            yield Bbox.from_extents(*(text_box(a, renderer).extents * old / dpi))
    finally:
        fig.set_dpi(old)


def _reduce_overflow(scene, fig, obstacles):
    """In a warned panel, shorten existing overhangs using only the allowed formats and quick orders."""
    if len(scene.panels) != 1 or not getattr(scene.texts, "event_options", ()):
        return
    labels = _drawn_labels(scene, fig)
    frames = np.array([a.axes.bbox.extents for a in labels])
    initial = _boxes(fig, scene.spec.dpi, labels)

    def excess(boxes):
        return np.maximum(0, (boxes[:, [1, 3]] - frames[:, [1, 3]]) * [-1, 1])

    limit = excess(initial)
    if not limit.max():
        return
    # Keep each label at its original x and never extend farther into a neighbouring strip.
    gap = STACK_GAP_PT * fig.dpi / 72
    frame = (frames[:, 0].max(), gap, frames[:, 2].min(), fig.bbox.y1 - gap)
    walls = list(_axis_boxes(scene, fig))
    paths = [line.get_path().transformed(line.get_transform()) for ax in scene.axes.values()
             for line in ax.lines if line.get_visible()]

    def contacts(fields):
        return {(i, j) for i, b in enumerate(fields) for j, w in enumerate(walls) if w.overlaps(b)}

    # A clipped original is unusable. Otherwise avoid introducing new contacts with the axes.
    clipped = initial[:, 1].min() < fig.bbox.y0 or initial[:, 3].max() > fig.bbox.y1
    previous = contacts(Bbox.from_extents(*b) for b in initial)
    chosen, saved, best = [], _state(scene.texts), None
    for changes in _alternatives(scene):
        if not _fit_frame(scene, fig, frame, labels, obstacles, gap, True, 0, None):
            continue
        boxes = _boxes(fig, scene.spec.dpi, labels)
        outside = excess(boxes)
        if np.any(outside > limit + 1e-7) or outside.sum() >= limit.sum() - 1e-7:
            continue
        fields = [Bbox.from_extents(*b) for b in boxes]
        hits = contacts(fields)
        if not clipped and hits - previous:
            continue
        score = (len(hits), outside.max(), outside.sum(),
                 sum(p.intersects_bbox(b, filled=False) for b in fields for p in paths))
        if best is None or score < best:
            chosen, saved, best = changes, _state(scene.texts), score
    _restore(scene.texts, saved)
    _record(chosen)


def fit_final(scene, fig, axes):
    """All strips and scales of a panel must fit with a single set of choices per item."""
    obstacles = fixed_boxes(scene, fig)
    failure = fit_formats(scene, fig, obstacles)
    if failure is None or _retry_legend(scene, fig) or _retry_table(scene, fig):
        return
    count, attempt = failure
    reason = (f"panel {scene.panel}: an event text leaves the frame of its axes or overlaps "
              f"another mark after fitting {count} labels with a {STACK_GAP_PT:g} pt gap "
              f"({attempt} allowed formats tried)")
    layout_issue(scene, "event-fit", reason)
    _reduce_overflow(scene, fig, obstacles)
