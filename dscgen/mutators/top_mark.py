"""Item 128, top-mark: a small mark, a cross, a plus or a dash, stands on the top of a peak: at the right answer's peak
point on the noise-free curve, the point the label rows give.

Decoration only: the mark is an artist added at draw_final over the curves (a dash lying on a flat top would be hidden
under the line), clipped to the axes, so the axis limits, the curves, the right answers and the label rows stay as
they were."""
from matplotlib.lines import Line2D

from ..draw import event_plot_points
from ..mutator import Mutator
from ..params import Choice, FloatRange

WHICH = ("all", "one per curve")
MARKS = {"cross": "x", "plus": "+", "dash": "_"}
STYLE = {"color": "black", "mew": 1.0, "ls": "none", "zorder": 2.1}  # over the curves (2)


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


def apply(scene, m):
    which, mark, size = m.draw("events"), MARKS[m.draw("mark")], m.draw("size")
    chosen = chosen_peaks(scene, m, which)

    def draw(scene, fig, axes):
        for line, ev in chosen:
            if line.handle is None:  # a line not drawn
                continue
            x, y = event_plot_points(scene, line, ev)["peak"]
            artist = Line2D([x], [y], marker=mark, markersize=size, **STYLE)
            artist.set_in_layout(False)
            axes[line.axes_name].add_artist(artist)  # not ax.plot: the data limits stay those of the curves
            m.record("at", [float(x), float(y)], into=ev)

    scene.on("draw_final", draw)


MUTATOR = Mutator(
    number=128, key="top-mark", stage="draw", title="Mark on the top", apply=apply,
    params={"events": Choice(WHICH), "mark": Choice(tuple(MARKS)), "size": FloatRange(lo=0, lo_open=True)},
)
