"""Final placement of the direction words of items 27, 28 and 84, on the unchanged canvas."""
from functools import lru_cache

import numpy as np
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.path import Path
from matplotlib.transforms import Bbox, ScaledTranslation

from .event_layout import inset_labels, legend_texts
from .layout_quality import layout_issue
from .marks import _distance_to_path, _under_word, start_index
from .names import fixed_legend
from .scene import PlotFailed
from .readability import _Mark, _slide
from .texts import CORNERS, is_drawn, text_box

LEADER_PT = 0.6  # Same fine stroke as a leader to a curve name (item 67).
SEARCH_BUDGET = 20000


class _NoFit(PlotFailed):
    """Only exhausted direction searches may retry with a warning."""


def _measure(scene, fig, words, dpi_out):
    """Enclose both the working and exported boxes, in working pixels. Include legends of parent and twin axes."""
    moving = {word for _, word in words}
    excluded = moving | legend_texts(scene)
    fixed = [t for group in ("other", "curve names", "event texts", "corner texts")
             for t in scene.texts.artists(group) if t not in excluded and t.get_visible() and t.get_text()]
    old = fig.dpi
    obstacles, legends, boxes = [], [], {w: [] for w in moving}
    try:
        for dpi in dict.fromkeys((old, dpi_out)):
            fig.set_dpi(dpi)
            renderer = fig.canvas.get_renderer()

            def scaled(box):
                return Bbox.from_extents(*(box.extents * (old / dpi)))

            for w in moving:
                boxes[w].append(scaled(text_box(w, renderer)))
            obstacles.extend(scaled(text_box(t, renderer)) for t in fixed if is_drawn(t.get_window_extent(renderer)))
            for name, ax in scene.axes.items():
                for artist in ax.texts:
                    arrow = getattr(artist, "arrow_patch", None)
                    if arrow is not None and artist.get_visible() and is_drawn(artist.get_window_extent(renderer)):
                        stroke = arrow.get_linewidth() * dpi / 144
                        obstacles.append(scaled(arrow.get_window_extent(renderer).padded(stroke)))
                legend = ax.get_legend()
                if legend is not None and legend.get_visible():
                    # Cover the legend border and the outer antialiased pixel.
                    frame = legend.get_frame()
                    legend_pad = 1 + (frame.get_linewidth() * dpi / 144 if frame.get_visible() else 0)
                    legends.append(scaled(legend.get_window_extent(renderer).padded(legend_pad)))
                if name in ("inset", "inset-other", "zoom-fragment") and ax.get_visible():
                    ax.get_tightbbox(renderer)
                    obstacles.append(scaled(ax.bbox))
                    obstacles.extend(scaled(text_box(a, renderer)) for a in inset_labels(ax))
    finally:
        fig.set_dpi(old)
    return boxes, obstacles + legends, legends


def _radius(handle, dpi):
    width = handle.get_linewidth()
    if handle.get_marker() not in ("None", None, ""):
        width = max(width, handle.get_markersize() + handle.get_markeredgewidth())
    return width * dpi / 144


def _spans(paths, dpi):
    """Project strokes and markers separately. Several words can share a horizontal span."""
    marks = {}
    for h, (p, _) in paths.items():
        if h.get_marker() not in ("None", None, ""):
            every = h.get_markevery()
            # Item 66 supplies exact indices, including for broken recordings.
            marks[h] = p.vertices[every] if isinstance(every, list) else p.vertices

    @lru_cache(maxsize=4096)
    def spans(h, left, right, gap):
        path, radius = paths[h]
        pad = radius + gap
        samples = _under_word(path, left - pad, right + pad)
        intervals = []
        if samples.size:
            # Merge only ranges that overlap. A line break may leave room for a word.
            low, high = samples.min(axis=1) - pad, samples.max(axis=1) + pad
            order = low.argsort()
            low, high = low[order], np.maximum.accumulate(high[order])
            starts = np.flatnonzero(low[1:] > high[:-1]) + 1
            intervals.extend(zip(low[np.r_[0, starts]], high[np.r_[starts - 1, -1]]))
        if h in marks:
            pad = _radius(h, dpi) + gap
            x, y = marks[h].T
            for v in y[(x >= left - pad) & (x <= right + pad) & np.isfinite(y)]:
                intervals.append((v - pad, v + pad))
        return intervals

    return spans


def _leader(word, box, line, paths, obstacles, spans, gap, up, arrow):
    """Connect a word to its own stroke without crossing any other mark. Stay within one word width."""
    dpi = word.figure.dpi
    half = LEADER_PT * dpi / 144
    pad = dpi / 72
    path, radius = paths[line.handle]
    frame = word.axes.bbox
    edge = box.y0 if up else box.y1
    sign = 1 if up else -1
    points = path.vertices
    finite = np.isfinite(points).all(axis=1)
    inside = finite & (points[:, 0] > box.x0 + pad) & (points[:, 0] < box.x1 - pad)
    points = points[inside]
    if not len(points):
        return
    x, y = points[np.argmax(sign * points[:, 1])]
    routes = [[(x, edge - sign * pad), (x, y)]]
    # A crossing near the extremum need not block the rest of the word.
    for x, y in points[np.linspace(0, len(points) - 1, 7, dtype=int)]:
        routes.append([(x, edge - sign * pad), (x, y)])
    # At an endpoint, a short elbow can go around the ends of intervening lines.
    start = path.vertices[start_index(path.vertices, line.direction)]
    if np.isfinite(start).all():
        side = -1 if word.get_ha() == "left" else 1
        end = box.x0 if side < 0 else box.x1
        if side * (end - start[0]) > gap + pad and radius + half + pad < gap:
            # Separate the stems of adjacent rows along the ends of the words.
            turn = end - side * pad if arrow else start[0] + side * gap
            routes.append([(turn, edge - sign * pad), (turn, start[1]),
                           (start[0] + side * (radius + half + pad), start[1])])
        if abs(end - start[0]) < pad and radius + half + pad < gap:
            turn = end + side * gap
            mid = edge + sign * pad
            routes.append([(end + side * pad, mid), (turn, mid), (turn, start[1]),
                           (start[0] + side * (radius + half + pad), start[1])])
    for route in routes:
        reach = (np.linalg.norm(np.subtract(route[0], route[-1])) if arrow else
                 np.linalg.norm(np.diff(route, axis=0), axis=1).sum())
        if reach > box.width:
            continue
        shaft = Path(route)
        bounds = shaft.get_extents().padded(half)
        if not all(frame.contains(*xy) for xy in bounds.get_points()):
            continue
        if any(shaft.intersects_bbox(b.padded(half), False) for b in obstacles):
            continue
        parts = [Bbox.from_extents(*np.minimum(a, b), *np.maximum(a, b)).padded(half) for a, b in zip(route, route[1:])]
        if any(lo <= part.y1 and hi >= part.y0 for h in paths if h is not line.handle
               for part in parts for lo, hi in spans(h, part.x0, part.x1, 0)):
            continue
        return route, parts


def _ink_clear(word, dx, dy, handles, spans, gap, dpi_out):
    """Prove the full gap around every painted column of a plain loop word at both resolutions."""
    fig = word.figure
    old, pos = fig.dpi, word.xyann
    try:
        word.xyann = dx * 72 / old, dy * 72 / old
        for dpi in dict.fromkeys((old, dpi_out)):
            fig.set_dpi(dpi)
            renderer = RendererAgg(*fig.bbox.size, dpi)
            word.draw(renderer)
            pixels = np.asarray(renderer.buffer_rgba())[:, :, 3]
            row, col = np.nonzero(pixels)
            if not len(row):
                return False
            scale = old / dpi
            for x in np.unique(col):
                painted = row[col == x]
                low = (pixels.shape[0] - painted.max() - 1) * scale
                high = (pixels.shape[0] - painted.min()) * scale
                if any(a <= high and b >= low for h in handles for a, b in spans(h, x * scale, (x + 1) * scale, gap)):
                    return False
    finally:
        word.xyann = pos
        fig.set_dpi(old)
    return True


def _options(line, word, boxes, paths, obstacles, legends, gap, slides, tolerance, spans=None, arrow=False, dpi_out=None):
    """Nearest clear vertical positions at each permitted horizontal offset, in layout pixels."""
    ax = word.axes
    frame = ax.bbox
    box = Bbox.union(boxes)
    own, radius = paths[line.handle]
    loop = slides is not None
    if spans is None:
        spans = _spans(paths, ax.figure.dpi)
    other = [h for h in paths if h is not line.handle and frame.overlaps(h.axes.bbox)]
    siblings = [b.handle for b in (line.parent or line).lines if b is not line and b.handle in paths]
    first = start_index(line.x, line.direction)
    ends = ax.transData.transform([(line.x[i], 0) for i in (first, len(line.x) - first - 1)])[:, 0]
    inward = 1 if ends[0] < ends[1] else -1
    if loop:
        shares = np.unique(np.r_[slides, np.linspace(0, slides[-1], 61)])
        indices = first + (1 if first == 0 else -1) * (shares * (len(line.x) - 1)).astype(int)
        offsets = ax.transData.transform(np.column_stack([line.x[indices], line.y_clean[indices]]))[:, 0] - ends[0]
        # Also align the word over its start, keeping its centre on the recording side at both dpi.
        offsets = np.r_[offsets, -inward * np.linspace(0, min(b.width for b in boxes) / 2, 9)[1:]]
        clean = Path(ax.transData.transform(np.column_stack([line.x, line.y_clean])))
    else:
        offsets = inward * np.linspace(0, min(b.width for b in boxes), 33)
    if siblings:
        above = np.nanmean(own.vertices[:, 1]) >= np.nanmean(
            np.concatenate([paths[h][0].vertices[:, 1] for h in siblings]))
    else:
        above = not arrow or ax.transData.transform(word.xy)[1] <= (frame.y0 + frame.y1) / 2

    clearance = gap if loop else gap / 2 if arrow else 0
    padding = gap / 2 if arrow else 0
    confusable = [h for h in other if to_rgba(h.get_color()) == to_rgba(line.handle.get_color())]
    alternate, leaders, narrow = [], [], []
    found = False
    if not loop:
        edges = [dx for b in obstacles
                 for dx in (b.x1 + padding + tolerance - box.x0, b.x0 - padding - tolerance - box.x1)
                 if 0 <= dx * inward <= abs(offsets[-1])]
        offsets = np.r_[offsets, edges]
    if arrow:
        offsets = np.r_[offsets, -inward * np.linspace(0, min(b.width for b in boxes) / 2, 17)[1:]]
    for dx in dict.fromkeys(offsets):
        left, right = box.x0 + dx, box.x1 + dx
        if left < frame.x0 or right > frame.x1:
            continue
        under = _under_word(own, left - radius, right + radius)
        if not under.size or under.max() < frame.y0 or under.min() > frame.y1:
            continue
        if loop:
            under = np.concatenate((under, _under_word(clean, left - radius, right + radius)))
        # A steep stroke just outside the word can approach its side as well as its baseline.
        own_spans = spans(line.handle, left, right, gap)
        high = max(under.max() + gap + radius, max(end for _, end in own_spans))
        low = min(under.min() - gap - radius, min(start for start, _ in own_spans))
        walls = [(b.y0 - padding, b.y1 + padding) for b in obstacles
                 if left - padding <= b.x1 and right + padding >= b.x0]
        walls.extend(interval for h in other for interval in spans(h, left, right, clearance))
        walls.sort()
        for up in (above, not above):
            edge = high if up else low
            if loop and word.get_bbox_patch() is None and dpi_out:
                # The descender of a "g" need not block the rest of the line. Only consider
                # near misses at the normal gap, without crossing or jumping any stroke.
                shift = edge - (box.y0 if up else box.y1) + (tolerance if up else -tolerance)
                trial = box.translated(dx, shift)
                if (frame.y0 <= trial.y0 and trial.y1 <= frame.y1
                        and not any(b.overlaps(trial) for b in obstacles)
                        and not any(a <= trial.y1 - gap and b >= trial.y0 + gap for a, b in walls)):
                    narrow.append((trial, dx, shift))
            # A single blocking edge may itself lead into another blocker.
            for a, b in (walls if up else reversed(walls)):
                if up and edge <= b and edge + box.height >= a:
                    edge = b + tolerance
                elif not up and edge >= a and edge - box.height <= b:
                    edge = a - tolerance
            # At the start item 84 can use one more row with a short leader, or leave
            # another 2 pt for a neighbour. All three positions must clear the same walls.
            steps = (0, box.height + padding + tolerance, padding) if arrow and dx * inward <= 0 else (0,)
            for step in steps:
                dy = edge - box.y0 + step if up else edge - box.y1 - step
                candidate = box.translated(dx, dy)
                if candidate.y0 < frame.y0 or candidate.y1 > frame.y1:
                    continue
                if step and any(a <= candidate.y1 and b >= candidate.y0 for a, b in walls):
                    continue
                center = boxes[-1].get_points().mean(axis=0) + [dx, dy]
                distance = _distance_to_path(center, own)
                if any(_distance_to_path(center, paths[h][0]) + tolerance < distance for h in siblings):
                    continue
                moved = step or edge != (high if up else low)
                nearer = any(_distance_to_path(center, paths[h][0]) + tolerance < distance for h in other)
                if step > padding or nearer and (moved or any(
                        _distance_to_path(center, paths[h][0]) + tolerance < distance for h in confusable)):
                    link = _leader(word, candidate, line, paths, obstacles, spans, gap, up, arrow)
                    if link is not None:
                        leaders.append((candidate, dx, dy, *link))
                elif nearer:
                    alternate.append((candidate, dx, dy))
                else:
                    found = True
                    yield candidate, dx, dy
    yield from alternate
    yield from leaders
    if not found and not alternate and not leaders:
        for trial, dx, dy in reversed(narrow):
            center = boxes[-1].get_points().mean(axis=0) + [dx, dy]
            distance = _distance_to_path(center, own)
            if any(_distance_to_path(center, paths[h][0]) + tolerance < distance for h in other):
                continue
            if _ink_clear(word, dx, dy, [line.handle, *other], spans, gap, dpi_out):
                yield trial, dx, dy


def _choose(options, gap):
    """Branch on the smallest domain, trying once per distinct set of choices left for later words."""
    if not all(options.values()):
        return None
    keys = list(options)
    choices = list(options.values())
    parts = [[(opt[0], *opt[4]) if len(opt) > 3 else (opt[0],) for opt in group] for group in choices]
    boxes = [np.array([Bbox.union(p).extents for p in group]).T for group in parts]
    allowed = {}

    def compatible(i, k, j):
        if (i, k, j) not in allowed:
            x, y, r, t = Bbox.union(parts[i][k]).padded(gap).extents
            left, bottom, right, top = boxes[j]
            free = (left > r) | (bottom > t) | (right < x) | (top < y)
            # The empty corners between a leader and its word are available to adjacent words.
            for m in np.flatnonzero(~free):
                if len(parts[i][k]) > 1 or len(parts[j][m]) > 1:
                    free[m] = not any(a.padded(gap).overlaps(b) for a in parts[i][k] for b in parts[j][m])
            allowed[i, k, j] = int.from_bytes(np.packbits(free, bitorder="little"), "little")
        return allowed[i, k, j]

    remaining = SEARCH_BUDGET

    def search(active):
        nonlocal remaining
        if not active:
            return {}
        i = min(active, key=lambda j: active[j].bit_count())
        bits = active[i]
        seen = set()
        while bits:
            if not remaining:
                raise _NoFit(f"direction word layout reached its search budget of {SEARCH_BUDGET} trials")
            remaining -= 1
            lowest = bits & -bits
            k = lowest.bit_length() - 1
            bits ^= lowest
            rest = {j: mask & compatible(i, k, j) for j, mask in active.items() if j != i}
            state = tuple(rest.values())
            # A failed superset of every remaining domain also rules out this branch.
            if 0 in state or state in seen or any(all(a & b == a for a, b in zip(state, prior)) for prior in seen):
                continue
            seen.add(state)
            found = search(rest)
            if found is not None:
                found[keys[i]] = choices[i][k][1:]
                return found
        return None

    # Disjoint horizontal ranges cannot constrain one another. A blocked end should not make us
    # enumerate every independent arrangement at the opposite end of the plot.
    components = []
    end = -np.inf
    for i in sorted(range(len(boxes)), key=lambda j: boxes[j][0].min()):
        if boxes[i][0].min() > end:
            components.append([])
        components[-1].append(i)
        end = max(end, boxes[i][2].max() + gap)
    result = {}
    for component in components:
        found = search({i: (1 << len(choices[i])) - 1 for i in sorted(component)})
        if found is None:
            return None
        result.update(found)
    return result


def _free_start(scene, fig, line, word, boxes, paths, obstacles, legends, gap, tolerance, spans):
    """Try a single slide of the automatic key within its assigned corner, only if it blocks this word."""
    if not legends or len(scene.axes) != 1 or fixed_legend(scene):
        return False
    corner = (scene.spec.legend or {}).get("loc")
    if corner not in CORNERS or scene.texts.artists("corner texts"):
        return False
    ax = word.axes
    legend = ax.get_legend()
    if legend is getattr(scene.texts, "event_legend", None):
        return False  # A further slide could separate an event label from its anchor.
    fixed = obstacles[:-len(legends)]
    marks = [_Mark(scene.panel, "main", legend, Bbox.union(legends))]
    marks.extend(_Mark(scene.panel, "main", word, box) for box in fixed)
    shifts = []
    for trial in _options(line, word, boxes, paths, fixed, [], gap, None, tolerance, spans):
        trial_marks = [_Mark(scene.panel, "main", word, trial[0])]
        if len(trial) > 3:
            trial_marks.extend(_Mark(scene.panel, "main", word, part) for part in trial[4])
        delta = _slide(ax, corner, marks + trial_marks, {legend}, fig.canvas.get_renderer())
        if delta is not None:
            shifts.append(delta)
    shift = min(shifts, key=lambda d: abs(d[0]) + abs(d[1]), default=None)
    if shift is None:
        return False
    anchor = legend.get_bbox_to_anchor().translated(*shift).transformed(ax.transAxes.inverted())
    legend.set_bbox_to_anchor(anchor.bounds)
    return True


def _fit_clear(scene, fig, words, gap_pt, slides, arrow, dpi, paths, spans):
    gap = gap_pt * fig.dpi / 72
    panel = getattr(scene, "panel", 0)
    failure = "a direction word cannot fit near its line's start without crossing a drawn line" if arrow else ""
    tolerance = 0.5 * fig.dpi / dpi
    for attempt in range(2):
        boxes, obstacles, legends = _measure(scene, fig, words, dpi)
        options, remaining = {}, {}
        for line, word in words:
            if line.handle in paths:
                remaining[word] = _options(line, word, boxes[word], paths, obstacles, legends, gap, slides,
                                           tolerance, spans, arrow, dpi)
                options[word] = [next(remaining[word], None)]
                if options[word][0] is not None:
                    continue
                if not attempt and slides is None and not arrow and _free_start(
                        scene, fig, line, word, boxes[word], paths, obstacles, legends, gap, tolerance, spans):
                    break  # both dpi and all words must be remeasured at the new legend position
            reason = failure or (f"panel {panel}: {line.direction} direction word cannot fit near curve "
                                 f"{line.index}, branch {line.branch} in the final frame with a {gap_pt:g} pt gap")
            if line.handle not in paths:
                raise PlotFailed(reason)
            raise _NoFit(reason)
        else:
            break
    spacing = gap if slides is not None else gap / 2 if arrow else 0
    chosen = _choose(options, spacing)
    if chosen is None:
        for word, choices in options.items():
            choices.extend(remaining[word])
        chosen = _choose(options, spacing)
    if chosen is None:
        raise _NoFit(failure or f"panel {panel}: cannot fit all {len(words)} direction words without overlap")
    return chosen


def _visible_start(path, frame, direction):
    """The recording can enter the frame between samples, including after a break."""
    clipped = path.cleaned(clip=frame.extents, remove_nans=True, simplify=False)
    ends = np.flatnonzero(clipped.codes == Path.LINETO)
    if not len(ends):
        raise PlotFailed("a direction word has no visible line segment")
    i = ends[0] - 1 if direction == "heating" else ends[-1]
    return np.clip(clipped.vertices[i], frame.p0, frame.p1)


def _prefer_own_line(line, boxes, paths, trials, gap):
    """Break readability ties by the closest line at both densities, prioritising confusable traces."""
    own = line.handle
    siblings = {b.handle for b in (line.parent or line).lines}
    others = [h for h in paths if h is not own and own.axes.bbox.overlaps(h.axes.bbox)]
    confusable = {h for h in others if h in siblings or to_rgba(h.get_color()) == to_rgba(own.get_color())}
    centers = [b.get_points().mean(axis=0) for b in boxes]
    best = None
    for cost, dx, dy in sorted(trials):
        if best is not None and cost[:-1] != best[0]:
            break
        ambiguity = 0
        for center in centers:
            point = center + [dx, dy]
            distance = _distance_to_path(point, paths[own][0])
            for h in others:
                lead = _distance_to_path(point, paths[h][0]) - distance
                if lead < 0:
                    ambiguity = max(ambiguity, 3 if h in confusable else 2)
                elif lead < gap:
                    ambiguity = max(ambiguity, 1)
                if best is not None and ambiguity >= best[1]:
                    break
            if best is not None and ambiguity >= best[1]:
                break
        if not ambiguity:
            return dx, dy
        if best is None or ambiguity < best[1]:
            best = cost[:-1], ambiguity, dx, dy
    return best[2:]


def _fallback(words, boxes, paths, obstacles, spans, gap, pixel):
    """Keep whole words near visible starts. Prefer separate rows, then clear other texts and strokes."""
    chosen, placed = {}, []
    for line, word in words:
        box = Bbox.union(boxes[word])
        frame = Bbox.intersection(word.axes.bbox, word.figure.bbox)
        if (line.handle not in paths or frame is None or not np.isfinite(box.extents).all()
                or np.any(box.size <= 0) or np.any(box.size > frame.size)):
            raise PlotFailed(f"cannot draw {line.direction} direction word for curve {line.index}, "
                             f"branch {line.branch} in its frame")
        path, radius = paths[line.handle]
        x, y = _visible_start(path, frame, line.direction)
        # Leave room for antialiasing at both resolutions, even in a short strip.
        margin = np.minimum(2 * pixel, (frame.size - box.size) / 2)
        low, high = frame.p0 + margin, frame.p1 - box.size - margin
        inward = 1 if word.get_ha() == "left" else -1
        start = x if inward == 1 else x - box.width
        # A two-pixel outward offset leaves room for a neighbour one word-width inward.
        offsets = np.r_[np.linspace(-0.5, 1, 13) * box.width, -2 * pixel]
        lefts = np.clip(start + inward * offsets, low[0], high[0])
        bottoms = np.linspace(low[1], high[1], 1 + int(np.ceil(high[1] - low[1])))
        tops = bottoms + box.height
        delta = bottoms + box.height / 2 - y
        distance = np.abs(delta)
        sides = [np.flatnonzero(delta < 0), np.flatnonzero(delta >= 0)]
        trials = []
        for left in np.unique(lefts):
            right = left + box.width

            def covered(fields):
                area = np.zeros_like(bottoms)
                for b in fields:
                    width = min(right, b.x1 + pixel) - max(left, b.x0 - pixel)
                    if width > 0:
                        area += width * np.maximum(0, np.minimum(tops, b.y1 + pixel)
                                                   - np.maximum(bottoms, b.y0 - pixel))
                return area

            strokes = np.zeros_like(bottoms)
            for h in paths:
                if frame.overlaps(h.axes.bbox):
                    for a, b in spans(h, left, right, pixel):
                        strokes += np.maximum(0, np.minimum(tops, b) - np.maximum(bottoms, a))
            # A distant empty part of the panel is not a useful place to label the start.
            shift = np.hypot(left - start + inward * 2 * pixel, distance - (gap + radius + box.height / 2))
            costs = (covered(placed), covered(obstacles), distance > box.width, strokes, shift)
            # Keep one candidate on each side so a nearby branch cannot hide a better choice.
            for rows in sides:
                if rows.size:
                    k = rows[np.lexsort([c[rows] for c in costs[::-1]])[0]]
                    trials.append((tuple(c[k] for c in costs), left - box.x0, bottoms[k] - box.y0))
        chosen[word] = _prefer_own_line(line, boxes[word], paths, trials, gap)
        placed.append(box.translated(*chosen[word]))
    return chosen


def fit_words(scene, fig, words, gap_pt, slides=None, *, arrow=False):
    """Fit the entire panel before moving any words. An impossible layout must never silently lose a direction."""
    if not words:
        return
    for line, word in words:
        if slides is not None:
            i = start_index(line.x, line.direction)
            word.xy = (line.x[i], line.y_clean[i])
        if slides is not None or arrow:
            word.xyann = (0, 0)
            word.set_annotation_clip(False)  # a clipped start still needs a visible word by the visible line
        left = (line.direction == "heating") != word.axes.xaxis_inverted()
        word.set_ha("left" if left else "right")
    dpi = scene.panels[0].spec.dpi if getattr(scene, "panels", None) else fig.dpi
    paths = {h: (h.get_transform().transform_path(h.get_path()), h.get_linewidth() * fig.dpi / 144)
             for h in scene.line_handles if h.get_visible()}
    spans = _spans(paths, fig.dpi)
    try:
        chosen = _fit_clear(scene, fig, words, gap_pt, slides, arrow, dpi, paths, spans)
    except _NoFit as exc:
        layout_issue(scene, "direction-fit", str(exc))
        boxes, obstacles, _ = _measure(scene, fig, words, dpi)
        chosen = _fallback(words, boxes, paths, obstacles, spans, gap_pt * fig.dpi / 72, max(1, fig.dpi / dpi))
    for word, (dx, dy, *leader) in chosen.items():
        if leader:
            coords = fig.transFigure.inverted().transform(leader[0])
            word.axes.add_artist(Line2D(*coords.T, color=word.get_color(), lw=LEADER_PT,
                                        transform=fig.transFigure, solid_capstyle="butt"))
        if slides is None and not arrow:
            word.set_transform(word.get_transform() + ScaledTranslation(dx / fig.dpi, dy / fig.dpi, fig.dpi_scale_trans))
        else:
            word.xyann = (dx * 72 / fig.dpi, dy * 72 / fig.dpi)
