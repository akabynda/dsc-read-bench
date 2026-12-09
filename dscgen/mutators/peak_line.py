"""Item 126, peak-line: under a peak a straight segment joins two points of the drawn curve, one left and one right of
the top, at t1 and t2 peak widths from it (the full width at half maximum of the noise-free peak), but not beyond the
ends of the recording or half the way to a neighbouring event of the curve.

Decoration only: the segment is an artist added at draw_final under the curves, clipped to the axes, so the axis
limits, the curves, the right answers and the label rows stay as they were."""
import numpy as np
from matplotlib.lines import Line2D

from ..mutator import Mutator
from ..params import Choice, FloatRange

WHICH = ("all", "one per curve")
LINES = {"solid": "-", "dashed": "--"}
STYLE = {"color": "black", "lw": 0.8, "zorder": 1.9}  # under the curves (2), over the grid (1.5)


def chosen_peaks(scene, m, which):
    """(line, event) of the peaks to mark: every drawn peak of every curve and its branches, or one random peak of each
    curve among all its lines, drawn from the mutator's stream and recorded in the curve's info as [branch, event]."""
    out = []
    for c in scene.curves:
        peaks = [(line, ev) for line in c.lines for ev in line.drawn_events if not ev.is_step]
        if which == "one per curve" and peaks:
            line, ev = peaks[int(m.rng.integers(len(peaks)))]
            m.record("peak", [line.branch, ev.index], into=c)
            peaks = [(line, ev)]
        out += peaks
    return out


def fwhm(T, size):
    """Full width at half maximum of the peak |profile| = size on the ascending grid T, its half-height crossings
    interpolated; where the profile does not fall to half inside the grid, the grid's end."""
    i = int(np.argmax(size))
    half = size[i] / 2
    below = np.flatnonzero(size[:i] < half)
    left = T[0] if not below.size else np.interp(half, size[below[-1]:below[-1] + 2], T[below[-1]:below[-1] + 2])
    above = np.flatnonzero(size[i:] < half)
    if not above.size:
        right = T[-1]
    else:
        k = i + above[0]
        right = np.interp(half, size[k - 1:k + 1][::-1], T[k - 1:k + 1][::-1])
    return float(right - left)


def center(ev):
    """Where an event is: its top or its Tg, from the right answers."""
    return ev.truth["peak_C"] if ev.truth["peak_C"] is not None else ev.truth["tg_C"]


def bounds(line, ev):
    """(low, high), °C: the ends of the line's recording and half the way from the event to each neighbouring drawn
    event of the line."""
    low, high = float(line.T[0]), float(line.T[-1])
    here = center(ev)
    for other in line.drawn_events:
        there = center(other)
        if other is not ev and there < here:
            low = max(low, (here + there) / 2)
        elif other is not ev and there > here:
            high = min(high, (here + there) / 2)
    return low, high


def ends(line, ev, t1, t2):
    """(T1, T2), °C: t1 peak widths left of the top and t2 right of it, within bounds()."""
    top = ev.truth["peak_C"]
    width = fwhm(line.fine, np.abs(ev.profile(line.fine)))
    low, high = bounds(line, ev)
    return max(top - t1 * width, low), min(top + t2 * width, high)


def on_curve(scene, line, T):
    """Points of the drawn curve (plot units) at temperatures T, on its polyline."""
    x = scene.units.x(np.asarray(T, float))
    return x, np.interp(x, line.x, line.y)


def apply(scene, m):
    which, t1, t2, style = m.draw("events"), m.draw("offset"), m.draw("offset"), LINES[m.draw("line")]
    chosen = chosen_peaks(scene, m, which)

    def draw(scene, fig, axes):
        for line, ev in chosen:
            if line.handle is None:  # a line not drawn
                continue
            T = ends(line, ev, t1, t2)
            x, y = on_curve(scene, line, T)
            artist = Line2D(x, y, ls=style, **STYLE)
            artist.set_in_layout(False)
            axes[line.axes_name].add_artist(artist)  # not ax.plot: the data limits stay those of the curves
            m.record("ends_C", [float(v) for v in T], into=ev)

    scene.on("draw_final", draw)


MUTATOR = Mutator(
    number=126, key="peak-line", stage="draw", title="Line under a peak", apply=apply,
    params={"events": Choice(WHICH), "offset": FloatRange(lo=1), "line": Choice(tuple(LINES))},
)
