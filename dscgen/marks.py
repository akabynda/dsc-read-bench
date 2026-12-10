"""Marks for draw-stage mutators: which way a curve, or a branch of it, was recorded."""
import numpy as np
from matplotlib.transforms import ScaledTranslation

from .scene import PlotFailed
from .texts import text_box

DIRECTIONS = ("heating", "cooling")


def _segments(path):
    """Finite adjacent vertices of a drawn path, preserving recording breaks."""
    a, b = path.vertices[:-1], path.vertices[1:]
    keep = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
    if path.codes is not None:
        keep &= path.codes[1:] != path.MOVETO
    return a[keep], b[keep]


def _under_word(path, low, high):
    """Display y values of the portions of line segments inside the word's horizontal span."""
    a, b = _segments(path)
    keep = (np.minimum(a[:, 0], b[:, 0]) <= high) & (np.maximum(a[:, 0], b[:, 0]) >= low)
    a, b = a[keep], b[keep]
    dx = b[:, 0] - a[:, 0]
    left = np.divide(low - a[:, 0], dx, out=np.zeros(len(a)), where=dx != 0)
    right = np.divide(high - a[:, 0], dx, out=np.ones(len(a)), where=dx != 0)
    fractions = np.clip(np.column_stack([left, right]), 0, 1)
    return a[:, 1, None] + fractions * (b[:, 1] - a[:, 1])[:, None]


def _distance_to_path(point, path):
    a, b = _segments(path)
    if not len(a):
        return float("inf")
    delta = b - a
    squared = np.sum(delta * delta, axis=1)
    fraction = np.divide(np.sum((point - a) * delta, axis=1), squared,
                         out=np.zeros(len(a)), where=squared > 0)
    return float(np.linalg.norm(a + np.clip(fraction, 0, 1)[:, None] * delta - point, axis=1).min())


def place_direction_words(scene, fig, words, gap_pt=4.0):
    """After layout, place each whole word beyond its drawn line over the word's width. Prefer the side away from
    the other branches, then the opposite side; if necessary move inward by at most one word-width. The anchor stays
    at the recorded start. A word must fit inside the axes, clear every line sharing its frame and earlier words,
    and remain closer to its own branch than another branch. An impossible placement raises PlotFailed."""
    if not words:
        return
    fig.canvas.draw()  # finalize locator-based axes (strips/insets) before measuring paths and styled words
    renderer = fig.canvas.get_renderer()
    gap = gap_pt * fig.dpi / 72
    handles = [h for h in scene.line_handles if h.get_visible()]
    paths = {h: h.get_transform().transform_path(h.get_path()) for h in handles}
    moving = {word for _, word in words}
    fixed = [t for t in scene.texts.artists("other") if t not in moving and t.get_visible() and t.get_text()]
    for line, word in words:
        ax, own = word.axes, paths[line.handle]
        frame = ax.get_window_extent(renderer)
        anchor = ax.transData.transform(word.xy)
        if not frame.contains(*anchor):  # a clipped recording start has no drawn annotation
            continue
        others = [paths[b.handle] for b in (line.parent or line).lines if b is not line and b.handle in paths]
        visible_y = own.vertices[np.isfinite(own.vertices).all(axis=1), 1]
        if others:
            other_y = np.concatenate([p.vertices[np.isfinite(p.vertices).all(axis=1), 1] for p in others])
            above = bool(np.mean(visible_y) >= np.mean(other_y))
        else:
            above = bool(anchor[1] <= (frame.y0 + frame.y1) / 2)
        i = start_index(line.x, line.direction)
        end = ax.transData.transform((line.x[len(line.x) - 1 - i], word.xy[1]))[0]
        inward = 1 if end > anchor[0] else -1
        word.set_ha("left" if inward > 0 else "right")
        word.xyann = (0, 0)
        width = text_box(word, renderer).width
        strokes = [(paths[h], h.get_linewidth() * fig.dpi / 144) for h in handles
                   if np.allclose(h.axes.bbox.bounds, frame.bounds)]
        own_stroke = line.handle.get_linewidth() * fig.dpi / 144
        placed = False
        for slide in np.linspace(0, width, 9):
            for up in (above, not above):
                word.set_va("bottom" if up else "top")
                word.xyann = (inward * slide * 72 / fig.dpi, 0)
                box = text_box(word, renderer)
                under = _under_word(own, box.x0 - own_stroke, box.x1 + own_stroke)
                if not under.size:
                    continue
                shift = (under.max() + gap + own_stroke - box.y0 if up
                         else under.min() - gap - own_stroke - box.y1)
                word.xyann = (word.xyann[0], float(shift) * 72 / fig.dpi)
                box = text_box(word, renderer)
                if not (frame.x0 <= box.x0 and box.x1 <= frame.x1 and frame.y0 <= box.y0 and box.y1 <= frame.y1):
                    continue
                if any(path.intersects_bbox(box.padded(stroke + gap / 2), filled=False) for path, stroke in strokes):
                    continue
                if any(box.padded(gap / 2).overlaps(text_box(t, renderer)) for t in fixed):
                    continue
                center = np.array([(box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2])
                distance = _distance_to_path(center, own)
                if any(_distance_to_path(center, other) + 0.5 < distance for other in others):
                    continue  # half a pixel of raster precision; do not label a neighbouring branch
                placed = True
                break
            if placed:
                break
        if not placed:
            raise PlotFailed("a direction word cannot fit near its line's start without crossing a drawn line")
        fixed.append(word)


def register_direction_mark(scene, line, artist):
    """Record a direction word or arrow on this line. Words also belong to the text group "other", with the line
    as their owner; a word already registered by a text helper keeps that registration."""
    line.direction_marks.append(artist)
    if artist.get_text() and artist not in scene.texts.artists("other"):
        scene.texts.add("other", artist, curve=line)
    return artist


def start_index(x, direction):
    """Index of the point where the recording starts: the left end on heating, the right end on cooling (x ascending)."""
    if direction not in DIRECTIONS:
        raise ValueError(f"unknown direction of recording {direction!r}")
    return 0 if direction == "heating" else len(x) - 1


def _finite_y(x, y, i):
    """y at index i, or interpolated from the finite points when the line is broken there."""
    if np.isfinite(y[i]):
        return float(y[i])
    ok = np.isfinite(y)
    return float(np.interp(x[i], x[ok], y[ok]))


def mark_direction(ax, x, y, direction, kind="word", word=None, at=0.5, length=0.06, offset_pt=6.0, **text_kw):
    """Mark the direction of recording of a line drawn on ax: x, y in plot units, x ascending; direction "heating"
    (recorded left to right) or "cooling" (right to left).

    kind="word": the word (default: the direction) just above the line's start, the left end on heating and the right
      end on cooling, aligned to run away from the start.
    kind="arrow": an arrow offset_pt points above the line, at the share `at` of its points, `length` of the x span of
      the line long, pointing right on heating and left on cooling.
    Other keywords go to the text or the arrow (color, fontsize, ...). Returns the matplotlib artist."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    up = ax.transData + ScaledTranslation(0, offset_pt / 72, ax.figure.dpi_scale_trans)
    if kind == "word":
        i = start_index(x, direction)
        return ax.text(x[i], _finite_y(x, y, i), word if word is not None else direction, transform=up,
                       ha="left" if direction == "heating" else "right", va="bottom", **text_kw)
    if kind == "arrow":
        start_index(x, direction)
        i = int(round(at * (len(x) - 1)))
        half = length * (x[-1] - x[0]) / 2
        sign = 1 if direction == "heating" else -1
        y_i = _finite_y(x, y, i)
        props = {"arrowstyle": "->", **({"color": text_kw.pop("color")} if "color" in text_kw else {})}
        return ax.annotate("", xy=(x[i] + sign * half, y_i), xytext=(x[i] - sign * half, y_i), xycoords=up,
                           textcoords=up, arrowprops=props, **text_kw)
    raise ValueError(f"unknown mark {kind!r}; marks are 'word' and 'arrow'")
