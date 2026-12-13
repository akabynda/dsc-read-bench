"""Item 105, axis-color: the lines of the axes, the frame and the tick marks take a color from a list, on the whole frame
or only on the top and right sides. Applied at draw_final to every axes."""
from ..mutator import Mutator
from ..params import Choice

COLORS = {"black": "#000000", "dark gray": "#404040", "light gray": "#b0b0b0", "blue": "#1a3fc4"}
PARTS = {"whole frame": ("left", "right", "top", "bottom"), "top and right only": ("right", "top")}
# Which side each tick line sits on: tick1 is the bottom (x axis) or left (y axis) one, tick2 the top or right one.
TICK_SIDES = {"x": ("bottom", "top"), "y": ("left", "right")}


def apply(scene, m):
    color, sides = COLORS[m.draw("color")], PARTS[m.draw("part")]

    def paint(scene, fig, axes):
        for ax in axes.values():
            for side, spine in ax.spines.items():
                if side in sides:
                    spine.set_edgecolor(color)
            for name, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
                if len(sides) == 4:
                    ax.tick_params(axis=name, which="both", color=color)  # ticks made later keep it
                for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                    for line, side in zip((tick.tick1line, tick.tick2line), TICK_SIDES[name]):
                        if side in sides:
                            line.set_color(color)
                            line.set_markeredgecolor(color)
    scene.on("draw_final", paint)


MUTATOR = Mutator(
    shared=True, number=105, _stream_id=140, key="axis-color", stage="draw", title="Color of the axes and the frame",
    apply=apply,
    params={"color": Choice(tuple(COLORS)), "part": Choice(tuple(PARTS))},
)
