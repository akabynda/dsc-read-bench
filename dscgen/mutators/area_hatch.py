"""Item 131, area-hatch: the area between a peak and the straight line under it is hatched or filled. The line joins two
points of the drawn curve, one left and one right of the top, at t1 and t2 peak widths from it (the full width at half
maximum of the noise-free peak), but not beyond the ends of the recording or half the way to a neighbouring event of
the curve; it is drawn too. The area follows the drawn curve between the two points.

Decoration only: the area and the line are artists added at draw_final under the curves, clipped to the axes, so the
axis limits, the curves, the right answers and the label rows stay as they were."""
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

from ..mutator import Mutator
from ..params import Choice, FloatRange

WHICH = ("all", "one per curve")
LOOKS = ("hatch", "fill")
LINE = {"color": "black", "lw": 0.8, "zorder": 1.9}  # under the curves (2), over the grid (1.5)
HATCH = {"hatch": "///", "hatchcolor": "0.4", "facecolor": "none", "edgecolor": "none", "lw": 0, "zorder": 1.8}
FILL_ALPHA = 0.3  # the fill is the curve's color, this opaque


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


def area(scene, line, T1, T2):
    """The outline of the area, plot units: the drawn curve from T1 to T2 (its points between them and the two ends on
    its polyline), closed by the straight line back from T2 to T1."""
    x1, x2 = scene.units.x(T1), scene.units.x(T2)
    inside = (line.x > x1) & (line.x < x2)
    x = np.concatenate([[x1], line.x[inside], [x2]])
    y = np.concatenate([np.interp([x1], line.x, line.y), line.y[inside], np.interp([x2], line.x, line.y)])
    return np.column_stack([x, y])


def apply(scene, m):
    which, look, t1, t2 = m.draw("events"), m.draw("look"), m.draw("offset"), m.draw("offset")
    chosen = chosen_peaks(scene, m, which)

    def draw(scene, fig, axes):
        for line, ev in chosen:
            if line.handle is None:  # a line not drawn
                continue
            ax = axes[line.axes_name]
            T1, T2 = ends(line, ev, t1, t2)
            xy = area(scene, line, T1, T2)
            if look == "hatch":
                patch = Polygon(xy, closed=True, **HATCH)
            else:
                patch = Polygon(xy, closed=True, facecolor=line.color, alpha=FILL_ALPHA, edgecolor="none", lw=0,
                                zorder=1.8)
            chord = Line2D(xy[[0, -1], 0], xy[[0, -1], 1], **LINE)
            for artist in (patch, chord):
                artist.set_in_layout(False)
                ax.add_artist(artist)  # not ax.fill or ax.plot: the data limits stay those of the curves
            m.record("ends_C", [float(T1), float(T2)], into=ev)

    scene.on("draw_final", draw)


MUTATOR = Mutator(
    number=131, key="area-hatch", stage="draw", title="Hatched area of a peak", apply=apply,
    params={"events": Choice(WHICH), "look": Choice(LOOKS), "offset": FloatRange(lo=1)},
)
