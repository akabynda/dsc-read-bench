"""Item 133, inset-other: inside the axes, in the corner where least is drawn, a small plot of something else, with its
own axes, numbers and labels: points along a random straight line, or a random smooth line. Its size is a share of the
plot's axes. The corner is chosen once the axes' limits are final, after the other items' draw_labels callbacks: the
lines, texts, legends and other insets drawn by then are marked on a grid over the axes, and the corner whose place,
with the inset's numbers and labels, holds the fewest marked cells wins. The inset is an axes without rows
(scene.add_inset); the core flags the points it covers."""
import numpy as np

from ..mutator import Mutator
from ..numbers import install
from ..params import Choice, FloatRange

AXES = "inset-other"
CORNERS = ("upper left", "upper right", "lower left", "lower right")
CELLS = 200          # the grid over the axes on which what is drawn is marked, cells per side
EDGE = 0.015         # between the inset with its numbers and the frame of the axes, share of the axes
TICK_SIZE = 6        # points: the inset's tick numbers and labels
# What such insets show in DSC papers (survey: enthalpy against grinding time, cocrystal-09-fig3-a-imc): x and y labels.
LABELS = (("Time (h)", "ΔH (J/g)"), ("Time (min)", "Onset (°C)"), ("Heating rate (K/min)", "Peak (°C)"),
          ("Content (wt%)", "Tg (°C)"), ("Pressure (MPa)", "Tm (°C)"), ("Cycle", "ΔH (J/g)"))
X_SPANS = (1, 5, 10, 20, 30, 50, 100)


def random_data(rng, kind):
    """x, y and the marker of the inset's data, all y above 0: 4 to 8 points along a random straight line with a
    little scatter, or a smooth line of 200 points, the sum of three random Gaussian bumps on a level, each at most a
    quarter of it."""
    span = float(X_SPANS[int(rng.integers(len(X_SPANS)))])
    level = float(rng.uniform(1, 100))
    if kind == "points":
        n = int(rng.integers(4, 9))
        x = np.sort(rng.uniform(0.03, 1, n)) * span
        y = level + rng.uniform(-0.8, 0.8) * level * x / span + rng.normal(0, 0.03 * level, n)
        return x, y, "s"
    x = np.linspace(0, span, 200)
    y = np.full(x.size, level)
    for _ in range(3):
        center, width = rng.uniform(0, span), rng.uniform(0.1, 0.4) * span
        y += rng.uniform(-0.25, 0.25) * level * np.exp(-0.5 * ((x - center) / width) ** 2)
    return x, y, ""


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
    kind, size = m.draw("data"), m.draw("size")
    x, y, marker = random_data(m.rng, kind)
    xlabel, ylabel = LABELS[int(m.rng.integers(len(LABELS)))]
    m.record("labels", [xlabel, ylabel])
    order = [CORNERS[i] for i in m.rng.permutation(len(CORNERS))]  # ties go to the first in a random order

    def fill(scene, inset):
        if marker:
            inset.plot(x, y, ls="none", marker=marker, ms=4, color="black")
        else:
            inset.plot(x, y, color="black", lw=1)
        size_pt = scene.texts.styles["tick numbers"].get("fontsize", TICK_SIZE)
        inset.tick_params(labelsize=size_pt)
        inset.set_xlabel(xlabel, fontsize=TICK_SIZE)
        inset.set_ylabel(ylabel, fontsize=TICK_SIZE)
        for label in (inset.xaxis.label, inset.yaxis.label):  # as the group's style will draw them, before measuring
            label.set(**scene.texts.styles["axis labels"])
        install(inset, {}, scene.spec.numbers)

    def place(scene, fig, axes):
        main = axes["main"]
        renderer = fig.canvas.get_renderer()
        main.get_xlim(), main.get_ylim()  # final limits
        probe = main.inset_axes((0.3, 0.3, size, size))  # measures how far numbers and labels reach out of the box
        fill(scene, probe)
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
        fill(scene, scene.add_inset(AXES, corner_bounds(corner, size, over)[0]))

    # placed after every other draw_labels callback registered by then, so that it sees what they draw
    scene.on("draw_curves", lambda scene, fig, axes: scene.on("draw_labels", place))


MUTATOR = Mutator(
    number=133, key="inset-other", stage="draw", title="Inset of other data", apply=apply,
    params={"data": Choice(("points", "line")), "size": FloatRange(lo=0, hi=0.5, lo_open=True, hi_open=True)},
)
