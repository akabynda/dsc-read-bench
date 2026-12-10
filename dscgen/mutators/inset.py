"""Item 132, inset: inside the axes, in the corner where least is drawn, a small plot with its own axes: the same lines
on a stretch around one random event, r of its widths long and not past the ends of its curve's recording; its size is a
share of the plot's axes, and an arrow may point from it to that stretch. The corner is chosen once the axes' limits are
final, after the other items' draw_labels callbacks: the lines, texts, legends and other insets drawn by then are marked
on a grid over the axes, and the corner whose place, with the inset's tick numbers, holds the fewest marked cells wins.
The inset is an axes without rows (scene.add_inset): it repeats the curves (decisions.md, point 10), and the core flags
the points it covers."""
from ..zooms import drawn_events, stretch, copy_lines, drawn_grid, corner_bounds, taken
import numpy as np

from ..mutator import Mutator
from ..numbers import install
from ..params import Choice, FloatRange

AXES = "inset"
CORNERS = ("upper left", "upper right", "lower left", "lower right")
CELLS = 200          # the grid over the axes on which what is drawn is marked, cells per side
EDGE = 0.015         # between the inset with its numbers and the frame of the axes, share of the axes
MARGIN = 0.05        # of the stretch's data range above and below it, as matplotlib's margins
TICK_SIZE = 6        # points: the inset's tick numbers


def apply(scene, m):
    events = drawn_events(scene)
    if not events:
        m.record("event", None)
        return
    line, ev = events[int(m.rng.integers(len(events)))]
    m.record("event", [line.index, line.branch, ev.index])
    r, size, arrow = m.draw("length"), m.draw("size"), m.draw("arrow")
    lo, hi = stretch(line, ev, r)
    m.record("stretch_C", [lo, hi])
    order = [CORNERS[i] for i in m.rng.permutation(len(CORNERS))]  # ties go to the first in a random order

    def fill(scene, inset, source):
        x0, x1 = sorted((scene.units.x(lo), scene.units.x(hi)))
        ys = copy_lines(source, inset, x0, x1)
        inset.set_xlim(*((x1, x0) if source.xaxis_inverted() else (x0, x1)))
        if ys.size:
            y0, y1 = float(ys.min()), float(ys.max())
            pad = MARGIN * (y1 - y0) if y1 > y0 else max(abs(y0), 1.0) * MARGIN
            inset.set_ylim(*((y1 + pad, y0 - pad) if source.yaxis_inverted() else (y0 - pad, y1 + pad)))
        inset.tick_params(labelsize=scene.texts.styles["tick numbers"].get("fontsize", TICK_SIZE))
        install(inset, {}, scene.spec.numbers)

    def place(scene, fig, axes):
        main, source = axes["main"], axes[line.axes_name]
        renderer = fig.canvas.get_renderer()
        main.get_xlim(), main.get_ylim()  # final limits
        probe = main.inset_axes((0.3, 0.3, size, size))  # measures how far the tick numbers reach out of the box
        fill(scene, probe, source)
        to_axes = main.transAxes.inverted().transform
        (bx0, by0), (bx1, by1) = to_axes(probe.get_window_extent(renderer).get_points())
        (tx0, ty0), (tx1, ty1) = to_axes(probe.get_tightbbox(renderer).get_points())
        probe.remove()
        over = (max(bx0 - tx0, 0), max(by0 - ty0, 0), max(tx1 - bx1, 0), max(ty1 - by1, 0))
        grid = drawn_grid(scene, fig, main)
        places = {corner: corner_bounds(corner, size, over)[1] for corner in CORNERS}
        scores = {corner: taken(grid, places[corner]) for corner in CORNERS}
        corner = min(order, key=lambda k: scores[k])
        m.record("corner", corner)
        m.record("drawn_cells", [scores[k] for k in CORNERS])
        m.record("places", [[float(v) for v in places[k]] for k in CORNERS])
        bounds, footprint = corner_bounds(corner, size, over)
        inset = scene.add_inset(AXES, bounds)
        fill(scene, inset, source)
        if arrow == "yes":
            target = event_point(scene, line, ev)
            fx, fy = to_axes(source.transData.transform(target))
            x0, y0, x1, y1 = footprint
            if x0 <= fx <= x1 and y0 <= fy <= y1:
                m.record("arrow_drawn", False)  # the event is under the inset
                return
            start = (float(np.clip(fx, x0, x1)), float(np.clip(fy, y0, y1)))
            main.annotate("", xy=target, xycoords=source.transData, xytext=start, textcoords="axes fraction",
                          arrowprops={"arrowstyle": "->", "color": "black", "lw": 0.8, "shrinkA": 0, "shrinkB": 3})
            m.record("arrow_drawn", True)

    # placed after every other draw_labels callback registered by then, so that it sees what they draw
    scene.on("draw_curves", lambda scene, fig, axes: scene.on("draw_labels", place))


def event_point(scene, line, ev):
    """The event's top (a peak) or Tg point (a step) on its line, plot units."""
    from ..draw import event_plot_points
    points = event_plot_points(scene, line, ev)
    return points["tg" if ev.is_step else "peak"]


MUTATOR = Mutator(
    number=132, key="inset", stage="draw", title="Inset", apply=apply,
    params={"length": FloatRange(lo=1, lo_open=True),
            "size": FloatRange(lo=0, hi=0.5, lo_open=True, hi_open=True),
            "arrow": Choice(("yes", "no"))},
)
