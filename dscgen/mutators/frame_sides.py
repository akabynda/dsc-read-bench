"""Item 102, frame-sides: which sides of the frame are drawn is chosen from a list; the tick marks on a side that is not
drawn go with it (the tick numbers and labels stay). Applied at draw_final to every axes; a right axis (it shares the
main box) follows the main box's sides but keeps its own scale-side spine and ticks. It changes no layout and no pixel
point."""
import numpy as np

from ..mutator import Mutator
from ..params import Choice

DRAWN = {"all four": ("left", "right", "top", "bottom"), "left and bottom": ("left", "bottom"),
         "bottom only": ("bottom",)}


def apply(scene, m):
    keep = DRAWN[m.draw("sides")]

    def hide(scene, fig, axes):
        for ax in axes.values():
            shared = ax is not axes["main"] and np.allclose(ax.get_position().bounds, axes["main"].get_position().bounds)
            # a right axis sits on the main box: its sides follow the main box's, but its own scale side stays
            off = [side for side in ax.spines if side not in keep and not (shared and side == "right")]
            for side in off:
                ax.spines[side].set_visible(False)
            if off:
                ax.tick_params(axis="both", which="both", **{side: False for side in off})
    scene.on("draw_final", hide)


MUTATOR = Mutator(
    shared=True, number=102, _stream_id=136, key="frame-sides", stage="draw", title="Sides of the frame", apply=apply,
    params={"sides": Choice(tuple(DRAWN))},
)
