"""Item 127, peak-limits: the start and the end of a peak are marked on the drawn curve, at t1 and t2 peak widths left
and right of the top (the full width at half maximum of the noise-free peak), but not beyond the ends of the recording
or half the way to a neighbouring event of the curve. A mark is a short vertical tick across the curve or a square
bracket whose serifs point toward the peak, as on the real panels with printed integration limits.

Decoration only: the marks are artists added at draw_final over the curves (under a noisy line they would be lost),
clipped to the axes, so the axis limits, the curves, the right answers and the label rows stay as they were."""
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.path import Path

from ..mutator import Mutator
from ..params import Choice, FloatRange

WHICH = ("all", "one per curve")
MARKS = ("tick", "bracket")
SIZE_PT = 10.0   # height of a mark, points
SERIF = 0.5      # a bracket's serif, in half heights
STYLE = {"color": "black", "mew": 1.0, "ls": "none", "zorder": 2.1, "markerfacecolor": "none"}  # over the curves (2)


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


def bracket(toward):
    """A square bracket as a marker path: the bar through the point, the serifs toward +x (toward = 1, "[") or -x
    (toward = -1, "]") on the screen."""
    s = SERIF * toward
    return Path([(s, 1), (0, 1), (0, -1), (s, -1)], [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO])


def apply(scene, m):
    which, mark, t1, t2 = m.draw("events"), m.draw("mark"), m.draw("offset"), m.draw("offset")
    chosen = chosen_peaks(scene, m, which)

    def draw(scene, fig, axes):
        for line, ev in chosen:
            if line.handle is None:  # a line not drawn
                continue
            ax = axes[line.axes_name]
            T = ends(line, ev, t1, t2)
            x, y = on_curve(scene, line, T)
            hotter = -1 if ax.xaxis_inverted() else 1  # the way to higher temperatures on the screen
            for xi, yi, toward in zip(x, y, (hotter, -hotter)):  # the serifs point toward the peak
                artist = Line2D([xi], [yi], marker="|" if mark == "tick" else bracket(toward), markersize=SIZE_PT,
                                **STYLE)
                artist.set_in_layout(False)
                ax.add_artist(artist)  # not ax.plot: the data limits stay those of the curves
            m.record("ends_C", [float(v) for v in T], into=ev)

    scene.on("draw_final", draw)


MUTATOR = Mutator(
    number=127, key="peak-limits", stage="draw", title="Limits of a peak", apply=apply,
    params={"events": Choice(WHICH), "mark": Choice(MARKS), "offset": FloatRange(lo=1)},
)
