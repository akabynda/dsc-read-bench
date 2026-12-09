"""Item 136, frame-sides: which sides of the frame are drawn is chosen from a list; the tick marks on a side that is not
drawn go with it. Applied at draw_final to every axes, so it changes no layout and no pixel point."""
from ..mutator import Mutator
from ..params import Choice

DRAWN = {"all four": ("left", "right", "top", "bottom"), "left and bottom": ("left", "bottom"),
         "bottom only": ("bottom",)}


def apply(scene, m):
    keep = DRAWN[m.draw("sides")]

    def hide(scene, fig, axes):
        for ax in axes.values():
            off = [side for side in ax.spines if side not in keep]
            for side in off:
                ax.spines[side].set_visible(False)
            if off:
                ax.tick_params(axis="both", which="both", **{side: False for side in off})
    scene.on("draw_final", hide)


MUTATOR = Mutator(
    number=136, key="frame-sides", stage="draw", title="Sides of the frame", apply=apply,
    params={"sides": Choice(tuple(DRAWN))},
)
