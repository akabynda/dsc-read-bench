"""Pairwise contacts in a laid-out figure at one DPI, before compositing or encoding."""
from collections import defaultdict
from copy import copy
from math import floor

import numpy as np
from matplotlib.backends.backend_agg import RendererAgg

from .geometry_objects import objects
from .names import auto_legend, the_legend
from .readability import _contact, _outside


# The first object supplies a glyph mask or a reserved field. Incidental crossings of
# strokes, markers on their line, arrow targets, grids and axes backgrounds are omitted.
_STROKES = ("curve", "marker", "line", "arrow")
_PAIRS = {
    "text": ("text", "legend", "frame", "legend-sample", "tick", "spine", "fill", *_STROKES),
    "legend": _STROKES,
    "inset": ("text", "legend", *_STROKES),
}


def _include(a, b, items):
    if a.kind == "inset":
        parent = b.parent
        while parent is not None:
            if parent == a.id:
                return False
            parent = items[parent].parent
        return b.legend is None
    if a.kind == "text":
        # Exclude the label's own field and leader. A stroke can cross both a
        # legend field and an individual glyph, even when the frame hides it.
        return a.legend is not b.artist and b.parent != a.id
    return True


def _candidates(items):
    """Sweep by left edge. Only retain pairs in the matrix whose boxes overlap."""
    active = []
    for item in sorted(items, key=lambda o: o.box.x0):
        x, y, right, top = item.box.extents
        active = [entry for entry in active if entry[0] > x]
        for _, low, high, other in active:
            if high <= y or low >= top:
                continue
            a, b = item, other
            if b.kind not in _PAIRS.get(a.kind, ()):
                a, b = b, a
            if b.kind in _PAIRS.get(a.kind, ()) and _include(a, b, items):
                yield a, b
        active.append((right, y, top, item))


def _draw(item, canvas):
    """Keep dash phase, hatch origin, clipping and annotation endpoints in display coordinates."""
    artist = copy(item.artist)
    artist.stale_callback = None
    if item.kind == "marker":
        artist.set_linestyle("none")
    elif item.kind in ("curve", "line"):
        artist.set_marker("none")
    canvas.clear()
    artist.draw(canvas)
    return np.asarray(canvas.buffer_rgba())[::-1, :, 3]


def _field(item):
    if item.kind == "inset":
        # Agg snaps half-pixel edges upward in top-left raster coordinates.
        height = int(item.artist.figure.bbox.height)
        x, y, right, top = item.box.extents
        return (floor(x + .5), height - floor(height - y + .5),
                floor(right + .5), height - floor(height - top + .5), None)
    x, y, w, h = item.mark.bounds
    mask = item.mark.masks[0 if item.kind == "text" else 1]
    return x, y, x + w, y + h, mask


def _overlap(a, b, alpha):
    """Positive alpha in both layers. Count only the common window, in bottom-up rows."""
    x, y, right, top, mask = _field(a)
    if b.mark is not None:
        u, v, r, t, alpha = _field(b)
    else:
        u, v, r, t = 0, 0, alpha.shape[1], alpha.shape[0]
    left, low, right, top = max(x, u), max(y, v), min(right, r), min(top, t)
    if left >= right or low >= top:
        return None
    hits = alpha[low-v:top-v, left-u:right-u] > 0
    if mask is not None:
        hits &= mask[low-y:top-y, left-x:right-x] > 0
    if pixels := np.count_nonzero(hits):
        row, col = np.unravel_index(hits.argmax(), hits.shape)
        return (int(left + col), int(low + row)), int(pixels)


def measure(scenes, fig, renderer):
    """Diagnose the current placement. Points are pixel indices from the top left."""
    items = objects(scenes, fig, renderer)
    width, height = map(int, fig.bbox.size)
    automatic = {key for s in scenes if auto_legend(s) and (key := the_legend(s.axes)) is not None
                 and key is not getattr(s.texts, "event_legend", None)}
    contacts = []
    counts = dict(bbox_candidates=0, error=0, warning=0, info=0)

    def report(a, b, severity, point, **details):
        counts[severity] += 1
        contacts.append(dict(a=a.id, b=b.id if b else None, rule=f"{a.kind}-{b.kind if b else 'edge'}",
                             severity=severity, point=[point[0], height - 1 - point[1]], **details))

    for item in items:
        if item.kind == "text" and (point := _outside(item.mark, width, height)):
            report(item, None, "error", point)

    # Group by the second object so even a long line crossing many labels is rendered
    # only once. Reuse one scratch layer. The small _Mark masks live only for this DPI.
    groups = defaultdict(list)
    for a, b in _candidates(items):
        counts["bbox_candidates"] += 1
        groups[b.id].append(a)
    canvas = None
    for index, fields in groups.items():
        b = items[index]
        alpha = None
        if b.mark is None:
            if canvas is None:
                canvas = RendererAgg(width, height, fig.dpi)
            alpha = _draw(b, canvas)
        for a in fields:
            if a.kind == "text" and b.mark is not None:
                # Preserve the existing backing, reserved-field and touching-edge rules.
                if point := _contact(a.mark, b.mark):
                    report(a, b, "error", point)
            elif hit := _overlap(a, b, alpha):
                point, pixels = hit
                severity = "info"
                if b.kind == "legend-sample":
                    severity = "error"
                elif a.artist in automatic:
                    severity = "warning"
                report(a, b, severity, point, pixels=pixels)

    return dict(dpi=fig.dpi, size=[width, height], objects=[o.record(height) for o in items],
                contacts=contacts, counts=counts)
