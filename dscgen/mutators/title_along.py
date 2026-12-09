"""Item 61, title-along: the place of an axis label along its axis, the middle in the base, is chosen for each axis
from start, middle and end. It is set on the labels of the main axes after they are written."""
from ..draw import text_turn
from ..mutator import Mutator
from ..params import Choice

PLACES = ("start", "middle", "end")
SHARE = {"start": 0.0, "middle": 0.5, "end": 1.0}


def fit_y_label(label):
    """Align the vertical axis label at its place along the axis (its y, 0, 0.5 or 1) for the way it runs: read bottom
    to top, top to bottom or horizontal, so that the text lies on the axis between its ends and clear of the numbers."""
    i = round(label.get_position()[1] * 2)
    turn = text_turn(label.get_rotation())
    if turn == 90:
        label.set_horizontalalignment(("left", "center", "right")[i])
        label.set_verticalalignment("bottom")
    elif turn == 270:
        label.set_horizontalalignment(("right", "center", "left")[i])
        label.set_verticalalignment("top")
    else:
        label.set_horizontalalignment("right")
        label.set_verticalalignment(("bottom", "center", "top")[i])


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
    number=61, key="title-along", stage="draw", title="Place of the label along the axis", apply=apply,
    params={"place": Choice(PLACES)},
)
