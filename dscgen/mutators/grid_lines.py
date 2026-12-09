"""Item 142, grid-lines: which grid lines are drawn is chosen from a list. Applied at draw_final to every axes: the
lines the look had are cleared, then the chosen ones are drawn, keeping the look's line style where it set one."""
from ..mutator import Mutator
from ..params import Choice

AXES = {"none": (), "vertical": ("x",), "horizontal": ("y",), "both": ("x", "y")}


def apply(scene, m):
    wanted = AXES[m.draw("lines")]

    def draw_grid(scene, fig, axes):
        for ax in axes.values():
            ax.grid(False)
            for name in wanted:
                ax.grid(True, axis=name, which="major")
    scene.on("draw_final", draw_grid)


MUTATOR = Mutator(
    number=142, key="grid-lines", stage="draw", title="Grid lines", apply=apply,
    params={"lines": Choice(tuple(AXES))},
)
