"""Final placement of the direction words of items 27 and 28, on the unchanged canvas."""
import numpy as np
from matplotlib.path import Path
from matplotlib.transforms import Bbox, ScaledTranslation

from .marks import _distance_to_path, _under_word, start_index
from .scene import PlotFailed
from .texts import is_drawn, text_box


def _measure(scene, fig, words):
    """Enclose both the working and exported boxes, in working pixels. Include legends of parent and twin axes."""
    moving = {word for _, word in words}
    fixed = [t for group in ("other", "curve names", "event texts", "corner texts")
             for t in scene.texts.artists(group) if t not in moving and t.get_visible() and t.get_text()]
    old = fig.dpi
    obstacles, legends, boxes = [], [], {w: [] for w in moving}
    try:
        for dpi in dict.fromkeys((old, scene.panels[0].spec.dpi)):
            fig.set_dpi(dpi)
            renderer = fig.canvas.get_renderer()

            def scaled(box):
                return Bbox.from_extents(*(box.extents * (old / dpi)))

            for w in moving:
                boxes[w].append(scaled(text_box(w, renderer)))
            obstacles.extend(scaled(text_box(t, renderer)) for t in fixed if is_drawn(t.get_window_extent(renderer)))
            for name, ax in scene.axes.items():
                legend = ax.get_legend()
                if legend is not None and legend.get_visible():
                    legends.append(scaled(legend.get_window_extent(renderer)))
                if name in ("inset", "inset-other", "zoom-fragment") and ax.get_visible():
                    obstacles.append(scaled(ax.get_tightbbox(renderer)))
    finally:
        fig.set_dpi(old)
    return boxes, obstacles + legends, legends


def _radius(handle, dpi):
    width = handle.get_linewidth()
    if handle.get_marker() not in ("None", None, ""):
        width = max(width, handle.get_markersize() + handle.get_markeredgewidth())
    return width * dpi / 144


def _options(line, word, boxes, paths, obstacles, legends, gap, slides, tolerance):
    """Translate the measured word, preserving the data anchor. Test complete drawn segments, including steep edges."""
    ax = word.axes
    frame = ax.bbox
    box = Bbox.union(boxes)
    own, radius = paths[line.handle]
    loop = slides is not None
    other = [(p, r) for h, (p, r) in paths.items() if h is not line.handle and frame.overlaps(h.axes.bbox)]
    first = start_index(line.x, line.direction)
    ends = ax.transData.transform([(line.x[i], 0) for i in (first, len(line.x) - first - 1)])[:, 0]
    inward = 1 if ends[0] < ends[1] else -1
    if loop:
        # Keep the original trial positions and refine the intervals between them.
        shares = np.unique(np.r_[slides, np.linspace(0, slides[-1], 61)])
        indices = first + (1 if first == 0 else -1) * (shares * (len(line.x) - 1)).astype(int)
        offsets = ax.transData.transform(np.column_stack([line.x[indices], line.y_clean[indices]]))[:, 0] - ends[0]
        sibling = next(b for b in (line.parent or line).lines if b is not line)
        above = np.nanmean(own.vertices[:, 1]) >= np.nanmean(paths[sibling.handle][0].vertices[:, 1])
        clean = Path(ax.transData.transform(np.column_stack([line.x, line.y_clean])))
    else:
        offsets = inward * np.linspace(0, min(b.width for b in boxes), 33)
        above = True

    alternate, displaced = [], []
    for dx in dict.fromkeys(offsets):
        left, right = box.x0 + dx, box.x1 + dx
        if left < frame.x0 or right > frame.x1:
            continue
        under = _under_word(own, left - radius, right + radius)
        if not under.size or under.max() < frame.y0 or under.min() > frame.y1:
            continue
        if loop:
            under = np.concatenate((under, _under_word(clean, left - radius, right + radius)))
        up, down = under.max() + gap + radius - box.y0, under.min() - gap - radius - box.y1
        shifts = [up, down] if above else [down, up]
        if not loop:
            # At a covered start, also try just beyond the edges of the legend.
            for b in legends:
                if left <= b.x1 and right >= b.x0:
                    shifts.extend((min(down, b.y0 - gap - box.y1), max(up, b.y1 + gap - box.y0)))
        # A neighbouring trace can cover the preferred side like a legend. Try beyond its nearest clear edge.
        for path, stroke in other:
            clearance = stroke + (gap if loop else tolerance)
            if any(path.intersects_bbox(box.translated(dx, dy).padded(clearance), filled=False) for dy in (up, down)):
                span = _under_word(path, left - clearance, right + clearance)
                if span.size:
                    shifts.extend((min(down, span.min() - clearance - box.y1),
                                   max(up, span.max() + clearance - box.y0)))
        for dy in dict.fromkeys(shifts):
            candidate = box.translated(dx, dy)
            if candidate.y0 < frame.y0 or candidate.y1 > frame.y1:
                continue
            if any(candidate.overlaps(b) for b in obstacles):
                continue
            if any(p.intersects_bbox(candidate.padded(r + (gap if loop else 0)), filled=False) for p, r in other):
                continue
            center = boxes[-1].get_points().mean(axis=0) + [dx, dy]
            distance = _distance_to_path(center, own)
            if loop and _distance_to_path(center, paths[sibling.handle][0]) + tolerance < distance:
                continue  # confusable branches share their colour
            if dy not in (up, down):
                displaced.append((candidate, dx, dy))
            elif any(_distance_to_path(center, p) + tolerance < distance for p, _ in other):
                alternate.append((candidate, dx, dy))
            else:
                yield candidate, dx, dy
    yield from alternate  # prefer proximity among different curves, whose words carry their own colours
    yield from sorted(displaced, key=lambda opt: abs(opt[2]))


def _choose(options, gap):
    """Branch on the smallest domain, trying once per distinct set of choices left for later words."""
    keys = list(options)
    choices = list(options.values())
    boxes = [np.array([opt[0].extents for opt in group]).T for group in choices]
    allowed = {}

    def compatible(i, k, j):
        if (i, k, j) not in allowed:
            x, y, r, t = choices[i][k][0].padded(gap).extents
            left, bottom, right, top = boxes[j]
            free = (left > r) | (bottom > t) | (right < x) | (top < y)
            allowed[i, k, j] = int.from_bytes(np.packbits(free, bitorder="little"), "little")
        return allowed[i, k, j]

    def search(active):
        if not active:
            return {}
        i = min(active, key=lambda j: active[j].bit_count())
        bits = active[i]
        seen = set()
        while bits:
            lowest = bits & -bits
            k = lowest.bit_length() - 1
            bits ^= lowest
            rest = {j: mask & compatible(i, k, j) for j, mask in active.items() if j != i}
            state = tuple(rest.values())
            if 0 in state or state in seen:
                continue
            seen.add(state)
            found = search(rest)
            if found is not None:
                found[keys[i]] = choices[i][k][1:]
                return found
        return None

    return search({i: (1 << len(group)) - 1 for i, group in enumerate(choices)})


def fit_words(scene, fig, words, gap_pt, slides=None):
    """Fit the entire panel before moving any words. An impossible layout must never silently lose a direction."""
    if not words:
        return
    gap = gap_pt * fig.dpi / 72
    for line, word in words:
        if slides is not None:
            i = start_index(line.x, line.direction)
            word.xy = (line.x[i], line.y_clean[i])
            word.xyann = (0, 0)
            word.set_annotation_clip(False)  # a clipped start still needs a visible word by the visible line
        left = (line.direction == "heating") != word.axes.xaxis_inverted()
        word.set_ha("left" if left else "right")
    boxes, obstacles, legends = _measure(scene, fig, words)
    paths = {h: (h.get_transform().transform_path(h.get_path()), _radius(h, fig.dpi))
             for h in scene.line_handles if h.get_visible()}
    options, remaining = {}, {}
    tolerance = 0.5 * fig.dpi / scene.panels[0].spec.dpi
    for line, word in words:
        if line.handle in paths:
            remaining[word] = _options(line, word, boxes[word], paths, obstacles, legends, gap, slides, tolerance)
            options[word] = [next(remaining[word], None)]
        if word not in options or options[word][0] is None:
            raise PlotFailed(f"panel {scene.panel}: {line.direction} direction word cannot fit near curve "
                             f"{line.index}, branch {line.branch} in the final frame with a {gap_pt:g} pt gap")
    spacing = gap if slides is not None else 0
    chosen = _choose(options, spacing)
    if chosen is None:
        for word, choices in options.items():
            choices.extend(remaining[word])
        chosen = _choose(options, spacing)
    if chosen is None:
        raise PlotFailed(f"panel {scene.panel}: cannot fit all {len(words)} direction words without overlap")
    for word, (dx, dy) in chosen.items():
        if slides is None:
            word.set_transform(word.get_transform() + ScaledTranslation(dx / fig.dpi, dy / fig.dpi, fig.dpi_scale_trans))
        else:
            word.xyann = (dx * 72 / fig.dpi, dy * 72 / fig.dpi)
