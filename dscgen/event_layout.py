"""Fit event annotations vertically at their own point once all panels have their final size."""
import numpy as np

from .scene import PlotFailed
from .texts import STACK_GAP_PT, is_drawn, text_box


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


def _blocked(scene, fig, boxes, obstacles):
    """Keep the fragment clear. A refit must not introduce contacts with already placed annotations."""
    others = [a for group in ("curve names", "corner texts", "other") for a in scene.texts.artists(group)
              if a.get_visible() and a.get_text() and a.axes is not None
              and is_drawn(a.get_window_extent(fig.canvas.get_renderer()))]
    fixed = _boxes(fig, scene.panels[0].spec.dpi, others) if others else []
    blocked = []
    for l, b, r, t in boxes:
        walls = [(y, top) for x, y, end, top in obstacles if l < end and x < r]
        walls.extend((y, top) for x, y, end, top in fixed if l < end and x < r and (t <= y or b >= top))
        blocked.append(walls)
    return blocked


def _place(boxes, owners, anchors, up, frame, gap, blocked):
    """Try different orders of the event stacks. Never move a label across its anchor or its own earlier texts."""
    left, low, right, high = boxes.T
    height = high - low
    if left.min() < frame[0] or right.max() > frame[2]:
        return None
    # All labels crossing a given x need disjoint vertical intervals there.
    sections = (left[:, None] <= left) & (right[:, None] > left)
    if np.max((height + gap) @ sections - gap) > frame[3] - frame[1]:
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
    return _vertical_order(low, height, up, frame, gap, near, blocked, owners)


def _vertical_order(low, height, up, frame, gap, near, blocked, owners):
    """Search bottom-to-top orders, preserving each stack. Only x-neighbours constrain an insertion."""
    n = len(low)
    floor = np.where(up, low, frame[1]).tolist()
    limit = np.where(up, frame[3] - height, low).tolist()
    h = height.tolist()
    if min(b - a for a, b in zip(floor, limit)) < 0:
        return None
    for walls in blocked:
        walls.sort()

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

    order = sorted(range(n), key=lambda i: (up[i], low[i]))
    # Bound the number of placements for large panels independently of the random streams.
    budget = 10000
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


def fit_final(scene, fig, axes):
    """The same physical frame can hold labels on several scales. Insets must not cover an event label."""
    renderer = fig.canvas.get_renderer()
    frames = {}
    for artist in scene.texts.artists("event texts"):
        if artist.get_visible() and is_drawn(artist.get_window_extent(renderer)):
            frames.setdefault(tuple(artist.axes.bbox.extents), []).append(artist)
    obstacles = [ax.bbox.extents.copy() for name, ax in axes.items() if name == "zoom-fragment"]
    gap = STACK_GAP_PT * fig.dpi / 72
    for frame, labels in frames.items():
        boxes = _boxes(fig, scene.panels[0].spec.dpi, labels)
        if _fits(boxes, frame, gap, obstacles):
            continue
        blocked = _blocked(scene, fig, boxes, obstacles)
        shifts = scene.texts._event_shifts
        boxes[:, [1, 3]] -= np.array([shifts.get(a, 0) for a in labels])[:, None] * fig.dpi / 72
        anchors = np.array([a.axes.transData.transform(a.xy) for a in labels])
        owners = [scene.texts.owner_detail(a) for a in labels]
        up = np.array([a.get_va() == "bottom" for a in labels])
        offsets = _place(boxes, owners, anchors, up, frame, gap, blocked)
        if offsets is not None:
            for a, offset in zip(labels, offsets):
                x, y = a.xyann
                dy = offset * 72 / fig.dpi
                a.xyann = x, y - shifts.get(a, 0) + dy
                shifts[a] = dy
            if _fits(_boxes(fig, scene.panels[0].spec.dpi, labels), frame, gap, obstacles):
                continue
        raise PlotFailed(f"panel {scene.panel}: an event text leaves the frame of its axes or overlaps "
                         f"another mark after fitting {len(labels)} labels with a {STACK_GAP_PT:g} pt gap")
