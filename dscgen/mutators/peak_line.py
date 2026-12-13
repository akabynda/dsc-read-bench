"""Item 92, peak-line: under a peak a straight segment joins two points of the drawn curve, one left and one right of
the top, at t1 and t2 peak widths from it (the full width at half maximum of the noise-free peak), but not beyond the
ends of the recording or half the way to a neighbouring event of the curve.

Decoration only: the segment is an artist added at draw_final under the curves, clipped to the axes, so the axis
limits, the curves, the right answers and the label rows stay as they were."""
from ..constructions import chosen_peaks, fwhm, center, bounds, ends, on_curve
from matplotlib.lines import Line2D

from ..draw import add_decoration
from ..mutator import Mutator
from ..params import Choice, FloatRange

WHICH = ("all", "one per curve")
LINES = {"solid": "-", "dashed": "--"}
STYLE = {"color": "black", "lw": 0.8, "zorder": 1.9}  # under the curves (2), over the grid (1.5)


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
            add_decoration(axes[line.axes_name], artist)  # not ax.plot: the data limits stay those of the curves
            m.record("ends_C", [float(v) for v in T], into=ev)

    scene.on("draw_final", draw)


MUTATOR = Mutator(
    number=92, _stream_id=126, key="peak-line", stage="draw", title="Line under a peak", apply=apply,
    params={"events": Choice(WHICH), "offset": FloatRange(lo=1), "line": Choice(tuple(LINES))},
)
