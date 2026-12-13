"""Item 93, peak-limits: the start and the end of a peak are marked on the drawn curve, at t1 and t2 peak widths left
and right of the top (the full width at half maximum of the noise-free peak), but not beyond the ends of the recording
or half the way to a neighbouring event of the curve. A mark is a short vertical tick across the curve or a square
bracket whose serifs point toward the peak, as on the real panels with printed integration limits.

Decoration only: the marks are artists added at draw_final over the curves (under a noisy line they would be lost),
clipped to the axes, so the axis limits, the curves, the right answers and the label rows stay as they were."""
from ..constructions import chosen_peaks, fwhm, center, bounds, ends, on_curve
from matplotlib.lines import Line2D
from matplotlib.path import Path

from ..draw import add_decoration
from ..mutator import Mutator
from ..params import Choice, FloatRange

WHICH = ("all", "one per curve")
MARKS = ("tick", "bracket")
SIZE_PT = 10.0   # height of a mark, points
SERIF = 0.5      # a bracket's serif, in half heights
STYLE = {"color": "black", "mew": 1.0, "ls": "none", "zorder": 2.1, "markerfacecolor": "none"}  # over the curves (2)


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
                add_decoration(ax, artist)  # not ax.plot: the data limits stay those of the curves
            m.record("ends_C", [float(v) for v in T], into=ev)

    scene.on("draw_final", draw)


MUTATOR = Mutator(
    number=93, _stream_id=127, key="peak-limits", stage="draw", title="Limits of a peak", apply=apply,
    params={"events": Choice(WHICH), "mark": Choice(MARKS), "offset": FloatRange(lo=1)},
)
