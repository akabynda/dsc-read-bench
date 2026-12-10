"""Marks for draw-stage mutators: which way a curve, or a branch of it, was recorded."""
import numpy as np
from matplotlib.transforms import ScaledTranslation

DIRECTIONS = ("heating", "cooling")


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
