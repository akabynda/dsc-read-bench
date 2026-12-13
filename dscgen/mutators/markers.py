"""Item 66, markers: markers on every curve, a lone one too, on recorded points equally many points apart. The number
and the size are drawn once for the plot, the shape and the fill per curve. The style goes into the curve's line
keywords, which its branches copy; which points carry a marker is set once the lines are final (layout_done), on each
drawn line from its own recorded points, so a line cut into pieces (item 22) keeps its markers where its points are."""
import numpy as np

from ..mutator import Mutator
from ..params import Choice, FloatRange, IntRange

SHAPES = {"square": "s", "circle": "o", "triangle": "^", "star": "*"}
FILLS = ("filled", "hollow")


def marker_indices(points, n):
    """n indices of 0 .. points-1, equally many points apart, centered: the first and the last near the ends, a single
    one in the middle; with more markers than points, one on each point."""
    n = min(n, points)
    if n == 1:
        return [(points - 1) // 2]
    step = (points - 1) // (n - 1)
    start = (points - 1 - step * (n - 1)) // 2
    return [start + step * i for i in range(n)]


def on_drawn_line(line, source, n):
    """The markevery list for a LineSpec drawing `source` (a curve or a branch): its marked points found in the drawn
    x (the same floats, unless a mutator cut the line), where the drawn line has a value."""
    idx = marker_indices(len(source.x), n)
    if line.x is source.x:
        return idx
    x, y = np.asarray(line.x, float), np.asarray(line.y, float)
    return [int(i) for i in np.flatnonzero(np.isin(x, source.x[idx]) & np.isfinite(y))]


def apply(scene, m):
    shapes = [m.draw("shape") for _ in scene.curves]
    fills = [m.draw("fill") for _ in scene.curves]
    n, size = m.draw("count"), m.draw("size")
    for c, shape, fill in zip(scene.curves, shapes, fills):
        c.line_kw.update(marker=SHAPES[shape], markersize=size)
        if fill == "hollow":
            c.line_kw["markerfacecolor"] = "none"

    def mark(scene):
        for line in scene.spec.lines:
            if line.curve is None:
                continue
            c = scene.curves[line.curve]
            source = c.branches[line.branch - 1] if line.branch else c
            every = on_drawn_line(line, source, n)
            if line.branch:  # the branches of a curve share one keyword dict: each gets its own
                line.kw = {**line.kw, "markevery": every}
            else:            # the curve's own dict, which other mutators may still change
                line.kw["markevery"] = every
    scene.on("layout_done", mark)


MUTATOR = Mutator(
    number=66, _stream_id=97, key="markers", stage="layout", title="Markers on the curves", apply=apply,
    params={"shape": Choice(tuple(SHAPES)), "fill": Choice(FILLS), "count": IntRange(lo=1),
            "size": FloatRange(lo=0, lo_open=True)},
)
