"""Item 129, vertical-line: a vertical line goes through the top of a peak or the middle of a step, at the right
answer's peak or Tg temperature: from the bottom edge of the axes to the top one, or from the event's point on the
noise-free curve (the point the label rows give) down to the temperature axis at the bottom of the frame.

Decoration only: the line is an artist added at draw_final, once the axis limits are final, under the curves and
clipped to the axes, so the axis limits, the curves, the right answers and the label rows stay as they were."""
from matplotlib.lines import Line2D

from ..draw import event_plot_points
from ..mutator import Mutator
from ..params import Choice

WHICH = ("all", "one per curve")
LENGTHS = ("edge to edge", "curve to axis")
LINES = {"solid": "-", "dashed": "--", "dotted": ":"}
STYLE = {"color": "black", "lw": 0.8, "zorder": 1.9}  # under the curves (2), over the grid (1.5)


def chosen_events(scene, m, which):
    """(line, event) of the events to mark: every drawn event of every curve and its branches, or one random event of
    each curve among all its lines, drawn from the mutator's stream and recorded in the curve's info as [branch,
    event]."""
    out = []
    for c in scene.curves:
        events = [(line, ev) for line in c.lines for ev in line.drawn_events]
        if which == "one per curve" and events:
            line, ev = events[int(m.rng.integers(len(events)))]
            m.record("event", [line.branch, ev.index], into=c)
            events = [(line, ev)]
        out += events
    return out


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
            artist.set_in_layout(False)
            ax.add_artist(artist)  # not ax.plot or axvline: the data limits stay those of the curves
            m.record("x", float(x), into=ev)
            m.record("y_ends", ends, into=ev)

    scene.on("draw_final", draw)


MUTATOR = Mutator(
    number=129, key="vertical-line", stage="draw", title="Vertical line", apply=apply,
    params={"events": Choice(WHICH), "length": Choice(LENGTHS), "line": Choice(tuple(LINES))},
)
