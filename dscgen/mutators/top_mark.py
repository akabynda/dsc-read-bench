"""Item 94, top-mark: a small mark, a cross, a plus or a dash, stands on the top of a peak: at the right answer's peak
point on the noise-free curve, the point the label rows give.

Decoration only: the mark is an artist added at draw_final over the curves (a dash lying on a flat top would be hidden
under the line), clipped to the axes, so the axis limits, the curves, the right answers and the label rows stay as
they were."""
from ..constructions import chosen_peaks
from matplotlib.lines import Line2D

from ..draw import event_plot_points
from ..draw import add_decoration
from ..mutator import Mutator
from ..params import Choice, FloatRange

WHICH = ("all", "one per curve")
MARKS = {"cross": "x", "plus": "+", "dash": "_"}
STYLE = {"color": "black", "mew": 1.0, "ls": "none", "zorder": 2.1}  # over the curves (2)


def apply(scene, m):
    which, mark, size = m.draw("events"), MARKS[m.draw("mark")], m.draw("size")
    chosen = chosen_peaks(scene, m, which)

    def draw(scene, fig, axes):
        for line, ev in chosen:
            if line.handle is None:  # a line not drawn
                continue
            x, y = event_plot_points(scene, line, ev)["peak"]
            artist = Line2D([x], [y], marker=mark, markersize=size, **STYLE)
            add_decoration(axes[line.axes_name], artist)  # not ax.plot: the data limits stay those of the curves
            ev.top_marker = artist  # a visual reference for this peak, not a foreground obstruction of it
            m.record("at", [float(x), float(y)], into=ev)

    scene.on("draw_final", draw)


MUTATOR = Mutator(
    number=94, _stream_id=128, key="top-mark", stage="draw", title="Mark on the top", apply=apply,
    params={"events": Choice(WHICH), "mark": Choice(tuple(MARKS)), "size": FloatRange(lo=0, lo_open=True)},
)
