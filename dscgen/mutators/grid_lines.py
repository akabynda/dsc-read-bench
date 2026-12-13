"""Item 107, grid-lines: which grid lines are drawn is chosen from a list. Applied at draw_final to the main axes and
every axes with a box of its own (an inset): the lines the look had are cleared, then the chosen ones are drawn in the
look's grid style (spec.grid), the default line where the look has none. An axes that shares the main box (a right axis)
gets no grid of its own."""
import numpy as np

from ..mutator import Mutator
from ..params import Choice

AXES = {"none": (), "vertical": ("x",), "horizontal": ("y",), "both": ("x", "y")}


def apply(scene, m):
    wanted = AXES[m.draw("lines")]

    def draw_grid(scene, fig, axes):
        style = {k: v for k, v in (scene.spec.grid or {}).items() if k not in ("visible", "which", "axis")}
        for ax in axes.values():
            if ax is not axes["main"] and np.allclose(ax.get_position().bounds, axes["main"].get_position().bounds):
                continue
            ax.grid(False)
            for name in wanted:
                ax.grid(True, axis=name, which="major", **style)
    scene.on("draw_final", draw_grid)


MUTATOR = Mutator(
    shared=True, number=107, _stream_id=142, key="grid-lines", stage="draw", title="Grid lines", apply=apply,
    params={"lines": Choice(tuple(AXES))},
)
