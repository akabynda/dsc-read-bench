"""Item 143, grid-style: the grid lines the plot has are drawn with a dash from a list and an opacity from [A, B]. A
plot with no grid (or an axis with none) keeps none. Applied at draw_final, after grid-lines (item 142)."""
from ..mutator import Mutator
from ..params import Choice, FloatRange

DASHES = {"solid": "-", "dashed": "--", "dotted": ":"}


def apply(scene, m):
    dash, density = DASHES[m.draw("line")], m.draw("density")

    def restyle(scene, fig, axes):
        for ax in axes.values():
            for axis in (ax.xaxis, ax.yaxis):
                if any(g.get_visible() for g in axis.get_gridlines()):
                    axis.grid(True, which="major", linestyle=dash, alpha=density)
    scene.on("draw_final", restyle)


MUTATOR = Mutator(
    number=143, key="grid-style", stage="draw", title="Look of the grid", apply=apply,
    params={"line": Choice(tuple(DASHES)), "density": FloatRange(lo=0, lo_open=True, hi=1)},
)
