"""Marks for draw-stage mutators: which way a curve, or a branch of it, was recorded."""
import numpy as np
from matplotlib.transforms import ScaledTranslation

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
    from .direction_layout import fit_words
    if not words:
        return
    fig.canvas.draw()
    fit_words(scene, fig, words, gap_pt, arrow=True)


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
