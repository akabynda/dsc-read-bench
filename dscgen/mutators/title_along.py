"""Item 41, title-along: the place of an axis label along its axis, the middle in the base, is chosen for each axis
from start, middle and end. It is set on the labels of the main axes after they are written."""
from ..draw import fit_y_label
from ..mutator import Mutator
from ..params import Choice

PLACES = ("start", "middle", "end")
SHARE = {"start": 0.0, "middle": 0.5, "end": 1.0}


def apply(scene, m):
    x, y = SHARE[m.draw("place")], SHARE[m.draw("place")]

    def place(scene, fig, axes):
        ax = axes["main"]
        ax.xaxis.label.set_x(x)
        ax.xaxis.label.set_horizontalalignment(("left", "center", "right")[round(x * 2)])
        ax.yaxis.label.set_y(y)
        fit_y_label(ax.yaxis.label)
    scene.on("draw_labels", place)


MUTATOR = Mutator(
    number=41, _stream_id=61, key="title-along", stage="draw", title="Place of the label along the axis", apply=apply,
    params={"place": Choice(PLACES)},
)
