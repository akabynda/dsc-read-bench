"""Item 83, event-arrow: an arrow or a plain line goes to events, its end at a peak's top or a step's middle (the
right answers' peak and Tg points on the noise-free curve). It comes from above, below, the left or the right, as
seen on the screen, and is a share of the axes' height long, drawn from [A, B]. Texts placed beside a peak before it
(items 79-82) on the side it comes from move out to its far end, so it does not cross them. The axes' margins widen
to make room for the arrows and the texts, as in the item's pictures (a right axis: its y limits); once the layout is
final each arrow takes its exact length, its far end cut at the frame if it would still leave it, so no arrow leaves
the frame. An arrow whose point lies outside the limits is not drawn."""

import numpy as np

from ..draw import event_plot_points
from ..event_texts import chosen_events, make_room, warn
from ..mutator import Mutator
from ..params import Choice, FloatRange

STYLES = {"arrow": "->", "line": "-"}
SIDES = {"top": (0, 1), "bottom": (0, -1), "left": (-1, 0), "right": (1, 0)}  # where the arrow comes from, on screen
GAP_PT = 2.0        # between the arrow's end and the point


def height_pt(ax):
    """The axes' height, points."""
    fig = ax.figure
    return ax.get_position().height * fig.get_size_inches()[1] * 72


def texts_in_the_way(scene, c, ev, side):
    """The texts beside a peak (event texts of other items) on the side the arrow comes from, above or below it on the
    screen: text_beside_event puts them at the bottom (va "bottom") or the top (va "top") of their box."""
    if ev.is_step or side[1] == 0:
        return []
    va = "bottom" if side[1] > 0 else "top"
    return [t for t in scene.texts.artists("event texts", curve=c, event=ev, branch=c.branch) if t.get_va() == va]


def apply(scene, m):
    which = m.draw("events")
    style, side, length = STYLES[m.draw("kind")], SIDES[m.draw("side")], m.draw("length")
    chosen = chosen_events(scene, m, which)
    arrows = []  # [event, arrow, texts moved out to its far end, their shift in points]

    def place(scene, fig, axes):
        for c, ev in chosen:
            ax = axes[c.axes_name]
            point = event_plot_points(scene, c, ev)["tg" if ev.is_step else "peak"]
            far = length * height_pt(ax)
            arrow = ax.annotate("", xy=point, xycoords="data", xytext=(side[0] * far, side[1] * far),
                                textcoords="offset points",
                                arrowprops={"arrowstyle": style, "color": "black", "lw": 1.0, "shrinkA": 0,
                                            "shrinkB": GAP_PT})
            scene.texts.own(arrow, c, ev)
            moved = texts_in_the_way(scene, c, ev, side)
            for t in moved:  # the texts the arrow would cross stand at its far end
                t.xyann = (t.xyann[0], t.xyann[1] + side[1] * far)
            arrows.append([ev, arrow, moved, far])
        make_room(scene, scene.texts.artists("event texts") + [a[1] for a in arrows])

    def exact(scene, fig, axes):
        """The length as a share of the final axes' height, the far end kept inside the frame; texts moved out to the
        far end follow it."""
        for entry in arrows:
            ev, arrow, moved, shifted = entry
            ax = arrow.axes
            px = length * height_pt(ax) * fig.dpi / 72
            at = ax.transData.transform(arrow.xy)
            box = ax.get_window_extent()
            if not (box.x0 <= at[0] <= box.x1 and box.y0 <= at[1] <= box.y1):  # its point is cut off: not drawn
                m.record("length", None, into=ev)
                continue
            end = np.clip(at + px * np.array(side), [box.x0, box.y0], [box.x1, box.y1])
            far = float(np.hypot(*(end - at))) * 72 / fig.dpi
            arrow.xyann = tuple(float(v) for v in (end - at) * 72 / fig.dpi)
            for t in moved:
                t.xyann = (t.xyann[0], t.xyann[1] + side[1] * (far - shifted))
            entry[3] = far
            m.record("length", far / height_pt(ax), into=ev)
        scene.texts.separate(fig, group="event texts")  # moved labels may now meet another event's texts
    scene.on("draw_curves", place)
    scene.on("draw_final", exact)


MUTATOR = Mutator(
    number=83, _stream_id=115, key="event-arrow", stage="draw", title="Arrow to an event", apply=apply, warn=warn,
    params={"events": Choice(("all", "one per curve")), "kind": Choice(tuple(STYLES)), "side": Choice(tuple(SIDES)),
            "length": FloatRange(lo=0, hi=1, lo_open=True, hi_open=True)},
)
