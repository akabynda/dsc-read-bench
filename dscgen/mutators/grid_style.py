"""Item 108, grid-style: the grid lines the plot has are drawn in black with a dash from a list and an opacity from
[A, B]. A plot with no grid (or an axis with none) keeps none; an axes that shares the main box (a right axis) has no grid
of its own and is left alone. Applied at draw_final, after grid-lines (item 107). The dash and opacity are recorded
when a grid was restyled, with `restyled` saying whether one was."""
import numpy as np

from ..mutator import Mutator
from ..params import Choice, FloatRange

DASHES = {"solid": "-", "dashed": "--", "dotted": ":"}
PARAMS = {"line": Choice(tuple(DASHES)), "density": FloatRange(lo=0, lo_open=True, hi=1)}


def apply(scene, m):
    # drawn here, from the mutator's own stream, and recorded only if a grid is restyled
    line, density = (PARAMS[name].draw(m.rng, m.settings[name]) for name in ("line", "density"))

    def restyle(scene, fig, axes):
        restyled = False
        for ax in axes.values():
            if ax is not axes["main"] and np.allclose(ax.get_position().bounds, axes["main"].get_position().bounds):
                continue
            for axis in (ax.xaxis, ax.yaxis):
                if any(g.get_visible() for g in axis.get_gridlines()):
                    axis.grid(True, which="major", color="black", linestyle=DASHES[line], alpha=density)
                    restyled = True
        m.record("restyled", restyled)
        if restyled:
            m.record("line", line)
            m.record("density", density)
    scene.on("draw_final", restyle)


MUTATOR = Mutator(
    shared=True, number=108, _stream_id=143, key="grid-style", stage="draw", title="Look of the grid",
    apply=apply, params=PARAMS,
)
