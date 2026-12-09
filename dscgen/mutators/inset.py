"""Item 132, inset: inside the axes, in the corner where least is drawn, a small plot with its own axes: the same lines
on a stretch around one random event, r of its widths long and not past the ends of its curve's recording; its size is a
share of the plot's axes, and an arrow may point from it to that stretch. The corner is chosen once the axes' limits are
final, after the other items' draw_labels callbacks: the lines, texts, legends and other insets drawn by then are marked
on a grid over the axes, and the corner whose place, with the inset's tick numbers, holds the fewest marked cells wins.
The inset is an axes without rows (scene.add_inset): it repeats the curves (decisions.md, point 10), and the core flags
the points it covers."""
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


def drawn_events(scene):
    """(line, event) for every drawn event of every line of the plot: curves and their branches."""
    return [(line, ev) for c in scene.curves for line in c.lines for ev in line.drawn_events]


def stretch(line, ev, r):
    """[lo, hi] in °C: r widths of the event around its place, not past the ends of the line's recording."""
    half = r * ev.p["width_K"] / 2
    return max(ev.center - half, float(line.T[0])), min(ev.center + half, float(line.T[-1]))


def copy_lines(source, target, x0, x1):
    """Every line drawn on `source` drawn again on `target` with its look, without a label; returns the y values of the
    copies within [x0, x1] (plot units), finite ones only."""
    ys = []
    for h in source.get_lines():
        x, y = (np.asarray(v, float) for v in h.get_data())
        target.plot(x, y, color=h.get_color(), ls=h.get_linestyle(), lw=h.get_linewidth(), marker=h.get_marker(),
                    ms=h.get_markersize(), alpha=h.get_alpha(), zorder=h.get_zorder())
        inside = (x >= x0) & (x <= x1) & np.isfinite(y)
        ys.append(y[inside])
    return np.concatenate(ys) if ys else np.array([])


def drawn_grid(scene, fig, main):
    """A CELLS × CELLS grid over the main axes (row 0 at the bottom): True where something is drawn: a point of a line
    of any axes on the main box (lines filled in between, so steep flanks count), or the box of a text, a legend, a
    patch or another axes drawn inside it."""
    renderer = fig.canvas.get_renderer()
    to_axes = main.transAxes.inverted().transform
    grid = np.zeros((CELLS, CELLS), bool)
    box = main.get_position().bounds
    over = [a for a in fig.axes if a is main or a.get_position().bounds == box]  # twins share the box
    for a in over:
        for h in a.get_lines():
            xy = np.asarray(h.get_xydata(), float)
            xy = xy[np.all(np.isfinite(xy), axis=1)]
            if len(xy) < 1:
                continue
            f = to_axes(a.transData.transform(xy))
            if len(f) > 1:  # points every half cell along each segment
                n = np.maximum(np.ceil(np.abs(np.diff(f, axis=0)).max(axis=1) * CELLS * 2), 1).astype(int)
                i = np.repeat(np.arange(len(n)), n)
                t = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + 1) / np.repeat(n, n)
                f = np.concatenate([f[:1], f[i] + t[:, None] * (f[i + 1] - f[i])])
            ok = np.all((f >= 0) & (f < 1), axis=1)
            cells = (f[ok] * CELLS).astype(int)
            grid[cells[:, 1], cells[:, 0]] = True
    boxes = [t.get_window_extent(renderer) for a in over for t in a.texts if t.get_visible() and t.get_text()]
    boxes += [a.get_legend().get_window_extent(renderer) for a in over if a.get_legend() is not None]
    boxes += [p.get_window_extent(renderer) for a in over for p in a.patches if p.get_visible()]
    boxes += [a.get_window_extent(renderer) for a in scene.axes.values() if a not in over and a.figure is fig
              and a.get_position().overlaps(main.get_position())]
    for b in boxes:
        (x0, y0), (x1, y1) = to_axes([[b.x0, b.y0], [b.x1, b.y1]])
        c0, c1 = (int(np.clip(v * CELLS, 0, CELLS)) for v in sorted((x0, x1)))
        r0, r1 = (int(np.clip(v * CELLS, 0, CELLS)) for v in sorted((y0, y1)))
        grid[r0:r1 + 1, c0:c1 + 1] = True
    return grid


def corner_bounds(corner, size, over):
    """(x0, y0, w, h) of an inset of `size` in a corner, in shares of the axes, so that its box with its tick numbers
    (`over`: how far they reach out of the box on the left, bottom, right and top) stays EDGE inside the frame. Returns
    the bounds and the place the inset takes with its numbers."""
    left, bottom, right, top = over
    x0 = EDGE + left if corner.endswith("left") else 1 - EDGE - right - size
    y0 = EDGE + bottom if corner.startswith("lower") else 1 - EDGE - top - size
    return (x0, y0, size, size), (x0 - left, y0 - bottom, x0 + size + right, y0 + size + top)


def taken(grid, place):
    x0, y0, x1, y1 = (int(np.clip(v * CELLS, 0, CELLS)) for v in place)
    return int(grid[y0:y1, x0:x1].sum())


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
