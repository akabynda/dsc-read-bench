"""Item 91, tangent: at a peak, the two straight lines of the onset construction are drawn, as the core's right answers
build them (generator.peak_answers, stages.truth_of): the tangent at the steepest point of an edge of the noise-free
peak, and the line along the curve without that peak (its extended baseline), meeting at the edge's onset. For the
edge the recording meets first this is the event's own onset; the other edge gets the same construction run from the
other end of the peak, the temperatures mirrored. Both lines go on beyond their intersection by r peak widths.

Decoration only: the lines are artists added at draw_final under the curves, clipped to the axes, so the axis limits,
the curves, the right answers and the label rows stay as they were."""
from ..constructions import chosen_peaks, fwhm, center, bounds
import numpy as np
from matplotlib.lines import Line2D

from ..draw import add_decoration
from ..mutator import Mutator
from ..params import Choice, FloatRange

WHICH = ("all", "one per curve")
EDGES = ("left", "right", "both")
LINES = {"solid": "-", "dashed": "--"}
BESIDE = 2.0   # the line along the curve runs this many peak widths outward from the intersection, within the bounds
STYLE = {"color": "black", "lw": 0.8, "zorder": 1.9}  # under the curves (2), over the grid (1.5)


def edge_construction(T, dev):
    """The onset construction of generator.peak_answers on T ascending from an edge toward the top: the steepest
    point of |dev| before its top, the slope there (> 0) and the temperature where its tangent meets dev = 0; also the
    height of the top and the sign of dev. None when the edge does not rise."""
    size = np.abs(dev)
    i_peak = int(np.argmax(size))
    slope = np.gradient(size, T)
    i = int(np.argmax(slope[: i_peak + 1]))
    if not slope[i] > 0:
        return None
    return {"steep": float(T[i]), "slope": float(slope[i]), "cross": float(T[i] - size[i] / slope[i]),
            "top": float(size[i_peak]), "sign": float(np.sign(dev[i_peak]))}


def construction(line, ev, low_side, r):
    """The two lines of the construction on one edge of a peak, in °C and W/g: {"tangent": (T, y), "beside": (T, y),
    "steep_C", "cross_C", "slope", "width_K"}. low_side: the edge at the low temperatures (run on T as it is) or the
    one at the high temperatures (run on -T, from the hot end). The tangent is the tangent of the noise-free peak alone
    at its steepest point, put on the straight line along the curve without the peak (its tangent at the
    intersection), so the two meet exactly where the construction's tangent meets the extended baseline; it runs
    inward to the height of the top. Both run r peak widths beyond the intersection; the line along the curve runs
    BESIDE widths outward, not past the end of the recording or half the way to a neighbouring event."""
    T = line.fine
    dev = ev.profile(T)
    k = edge_construction(T, dev) if low_side else edge_construction(-T[::-1], dev[::-1])
    if k is None:
        return None
    inward = 1.0 if low_side else -1.0  # the way from the intersection toward the peak, in °C
    steep, cross = (k["steep"], k["cross"]) if low_side else (-k["steep"], -k["cross"])
    width = fwhm(T, np.abs(dev))

    def beside_at(t):  # the noise-free curve without this peak, W/g
        t = np.asarray(t, float)
        return line.baseline_at(t) + line.events_at(t) - ev.profile(t)

    d = T[1] - T[0]
    b0 = float(beside_at([cross])[0])
    b1 = float(np.diff(beside_at([cross - d, cross + d]))[0] / (2 * d))
    rise = k["sign"] * k["slope"] * inward  # the peak's tangent, W/g per K, along T

    def beside(t):
        return b0 + b1 * (t - cross)

    def tangent(t):
        return beside(t) + rise * (t - cross)

    low, high = bounds(line, ev)
    limit = low if low_side else high
    outer = cross - inward * BESIDE * width
    outer = max(outer, min(limit, cross)) if low_side else min(outer, max(limit, cross))
    beyond = r * width
    t_tan = np.array([cross - inward * beyond, cross + inward * k["top"] / k["slope"]])
    t_side = np.array([outer, cross + inward * beyond])
    return {"tangent": (t_tan, tangent(t_tan)), "beside": (t_side, beside(t_side)), "steep_C": steep,
            "cross_C": cross, "slope": rise, "width_K": width}


def screen_sides(ax, edge):
    """Which edges, as low_side flags, the drawn edge choice means on the screen: left is the low temperatures unless
    the x axis is inverted."""
    flipped = ax.xaxis_inverted()
    return {"left": [not flipped], "right": [flipped], "both": [True, False]}[edge]


def apply(scene, m):
    which, edge, r, style = m.draw("events"), m.draw("edge"), m.draw("beyond"), LINES[m.draw("line")]
    chosen = chosen_peaks(scene, m, which)

    def draw(scene, fig, axes):
        for line, ev in chosen:
            if line.handle is None:  # a line not drawn
                continue
            ax = axes[line.axes_name]
            for low_side in screen_sides(ax, edge):
                k = construction(line, ev, low_side, r)
                if k is None:
                    continue
                drawn = {}
                for part in ("beside", "tangent"):
                    t, y = k[part]
                    x, yy = scene.units.x(t), line.y_map(y)
                    artist = Line2D(x, yy, ls=style, **STYLE)
                    add_decoration(ax, artist)  # not ax.plot: the data limits stay those of the curves
                    drawn[part] = [[float(x[0]), float(yy[0])], [float(x[1]), float(yy[1])]]
                m.record("lines", {"edge": "low" if low_side else "high", "steep_C": k["steep_C"],
                                   "cross_C": k["cross_C"], "width_K": k["width_K"], **drawn}, into=ev)

    scene.on("draw_final", draw)


MUTATOR = Mutator(
    number=91, _stream_id=125, key="tangent", stage="draw", title="Tangent", apply=apply,
    params={"events": Choice(WHICH), "edge": Choice(EDGES), "beyond": FloatRange(lo=0),
            "line": Choice(tuple(LINES))},
)
