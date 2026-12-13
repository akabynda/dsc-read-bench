"""Item 50, tick-sides: the ticks stand on the sides the option says, on every axes. The side where an axis's numbers
stand is its home side (left or bottom; a right axis's right side, a top axis's top side). "left and bottom" puts ticks
on the home sides, "all four" on both sides of each axis, except that a side holding the numbers of a twin (an axes in
the same box) keeps only that axes' ticks, "bottom only" on the x axis's home side, "none" on no side. Numbers are not
moved."""
from ..mutator import Mutator
from ..params import Choice

LAST = 10_000  # order within the draw stage: after the mutators that add axes
SIDES = ("left and bottom", "all four", "bottom only", "none")


def apply(scene, m):
    option = m.draw("sides")

    def place(scene, fig, axes):
        home = {}  # axes -> {axis name: its home side}
        for ax in scene.axes.values():
            home[ax] = {"x": "top" if ax.xaxis.get_label_position() == "top" else "bottom",
                        "y": "right" if ax.yaxis.get_label_position() == "right" else "left"}
        for ax in axes.values():
            for axis, sides in (("x", ("bottom", "top")), ("y", ("left", "right"))):
                mine = home[ax][axis]
                # a side that holds the numbers of an axes in the same box (a twin) keeps that axes' ticks only
                taken = {home[o][axis] for o in scene.axes.values()
                         if o is not ax and o.get_position().bounds == ax.get_position().bounds}
                on = {}
                for side in sides:
                    if side == mine:
                        on[side] = option != "none" and (axis == "x" or option != "bottom only")
                    else:
                        on[side] = option == "all four" and side not in taken
                ax.tick_params(axis=axis, which="both", **on)
    scene.on_axes_ready(place)


MUTATOR = Mutator(number=50, _stream_id=74, key="tick-sides", stage="draw", title="Sides with ticks",
                  apply=apply, order=LAST,
                  params={"sides": Choice(SIDES)})
