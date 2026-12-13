"""Item 95, vertical-line: a vertical line goes through the top of a peak or the middle of a step, at the right
answer's peak or Tg temperature: from the bottom edge of the axes to the top one, or from the event's point on the
noise-free curve (the point the label rows give) down to the temperature axis at the bottom of the frame.

Decoration only: the line is an artist added at draw_final, once the axis limits are final, under the curves and
clipped to the axes, so the axis limits, the curves, the right answers and the label rows stay as they were."""
from ..constructions import chosen_events
from matplotlib.lines import Line2D

from ..draw import event_plot_points
from ..draw import add_decoration
from ..mutator import Mutator
from ..params import Choice

WHICH = ("all", "one per curve")
LENGTHS = ("edge to edge", "curve to axis")
LINES = {"solid": "-", "dashed": "--", "dotted": ":"}
STYLE = {"color": "black", "lw": 0.8, "zorder": 1.9}  # under the curves (2), over the grid (1.5)


def apply(scene, m):
    which, length, style = m.draw("events"), m.draw("length"), LINES[m.draw("line")]
    chosen = chosen_events(scene, m, which)

    def draw(scene, fig, axes):
        for line, ev in chosen:
            if line.handle is None:  # a line not drawn
                continue
            ax = axes[line.axes_name]
            x, y = event_plot_points(scene, line, ev)["tg" if ev.is_step else "peak"]
            bottom, top = (float(v) for v in ax.get_ylim())  # on the screen, also with the y axis inverted
            if length == "edge to edge":  # x in data, y in fractions of the axes: bottom to top whatever the limits
                artist = Line2D([x, x], [0, 1], transform=ax.get_xaxis_transform(), ls=style, **STYLE)
                ends = [bottom, top]
            else:
                artist = Line2D([x, x], [y, bottom], ls=style, **STYLE)
                ends = [float(y), bottom]
            add_decoration(ax, artist)  # not ax.plot or axvline: the data limits stay those of the curves
            m.record("x", float(x), into=ev)
            m.record("y_ends", ends, into=ev)

    scene.on("draw_final", draw)


MUTATOR = Mutator(
    number=95, _stream_id=129, key="vertical-line", stage="draw", title="Vertical line", apply=apply,
    params={"events": Choice(WHICH), "length": Choice(LENGTHS), "line": Choice(tuple(LINES))},
)
