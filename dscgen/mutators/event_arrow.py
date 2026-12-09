"""Item 115, event-arrow: an arrow or a plain line goes to events, its end at a peak's top or a step's middle (the
right answers' peak and Tg points on the noise-free curve). It comes from above, below, the left or the right, as
seen on the screen, and is a share of the axes' height long, drawn from [A, B]. Texts placed beside a peak before it
(items 111-114) on the side it comes from move out to its far end, so it does not cross them. The axes' margins widen
to make room for the arrows and the texts, as in the item's pictures (a right axis: its y limits); once the layout is
final each arrow takes its exact length, its far end cut at the frame if it would still leave it, so no arrow leaves
the frame. An arrow whose point lies outside the limits is not drawn."""
from contextlib import contextmanager

import numpy as np
from matplotlib.transforms import Bbox

from ..draw import event_plot_points
from ..mutator import Mutator
from ..params import Choice, FloatRange

STYLES = {"arrow": "->", "line": "-"}
SIDES = {"top": (0, 1), "bottom": (0, -1), "left": (-1, 0), "right": (1, 0)}  # where the arrow comes from, on screen
GAP_PT = 2.0        # between the arrow's end and the point
ROOM_PAD_PT = 3.0   # room left between the texts and the frame, points
MAX_MARGIN = 1.0    # a margin never grows beyond the drawn data's range
LAYOUT_SHARE = 0.85  # the final layout may leave the axes this share of their size when the room is made


def chosen_events(scene, m, which, keep=lambda ev: True):
    """(curve, event) pairs to mark: every drawn event that `keep` accepts, or one of them at random on each curve."""
    out = []
    for c in scene.curves:
        events = [ev for ev in c.drawn_events if keep(ev)]
        if events and which == "all":
            out += [(c, ev) for ev in events]
        elif events:
            out.append((c, events[int(m.rng.integers(len(events)))]))
    return out


def is_drawn(box):
    """False for the 1 × 1 pixel box matplotlib gives a text it does not draw (its point outside the limits)."""
    return not np.array_equal(box.get_points(), Bbox.unit().get_points())


@contextmanager
def drawn_view(scene, ax):
    """The main axes as the renderer shows them once the draw_curves hooks are done (draw.apply_limits): limits from
    spec.limits for the data drawn so far, inverted where they are; the axes are given back as they were after."""
    saved = ax.get_xlim(), ax.get_ylim(), ax.get_autoscalex_on(), ax.get_autoscaley_on()
    for name, interval, setter in (("x", ax.dataLim.intervalx, ax.set_xlim), ("y", ax.dataLim.intervaly, ax.set_ylim)):
        lim = scene.spec.limits[name]
        low, high = lim.resolve(*interval)
        setter((high, low) if lim.inverted else (low, high))
    try:
        yield
    finally:
        ax.set_xlim(saved[0])
        ax.set_ylim(saved[1])
        ax.set_autoscalex_on(saved[2])
        ax.set_autoscaley_on(saved[3])


def extent(ax, artists, pad):
    """(x_lo, x_hi), (y_lo, y_hi) in ax's data of the drawn artists' boxes, pad pixels added; None if none is drawn."""
    renderer = ax.figure.canvas.get_renderer()
    boxes = [b for b in (a.get_window_extent(renderer) for a in artists) if is_drawn(b)]
    if not boxes:
        return None
    corners = ax.transData.inverted().transform([[min(b.x0 for b in boxes) - pad, min(b.y0 for b in boxes) - pad],
                                                 [max(b.x1 for b in boxes) + pad, max(b.y1 for b in boxes) + pad]])
    return tuple(sorted(corners[:, k]) for k in (0, 1))


def wider(margins, data, reach, free=(True, True)):
    """The margins (shares of the data's range below and above) widened, up to MAX_MARGIN, so that `reach` (low, high)
    lies inside even if the final layout leaves the axes LAYOUT_SHARE of their size: what reaches beyond the data is
    sizes in points, which take that much more of the axes then. Only the sides marked free change. None when nothing
    changes."""
    lo, hi = data
    if not hi > lo:
        return None
    need = (min(MAX_MARGIN, (lo - reach[0]) / (hi - lo) / LAYOUT_SHARE),
            min(MAX_MARGIN, (reach[1] - hi) / (hi - lo) / LAYOUT_SHARE))
    new = tuple(max(m, n) if f else m for m, n, f in zip(margins, need, free))
    return new if any(n > m + 1e-6 for m, n in zip(margins, new)) else None


def make_room(scene, artists, pad_pt=ROOM_PAD_PT):
    """Widen the margins of each axes the artists are on until the drawn ones lie inside its frame with pad_pt to
    spare. The main axes' margins are data (spec.limits; a side with an explicit limit is left as it is); another
    axes on the same box (a right axis, sharing x) has its y limits set from its data. A text not drawn, its point
    outside the limits, is left out. From a draw_curves hook."""
    groups = {}
    for a in artists:
        if a.get_visible() and a.axes is not None:
            groups.setdefault(id(a.axes), (a.axes, []))[1].append(a)
    for ax, group in groups.values():
        px = pad_pt * ax.figure.dpi / 72
        if ax is scene.axes.get("main"):
            for _ in range(8):  # the texts keep their size in points while the scale changes: a few rounds settle it
                with drawn_view(scene, ax):
                    reach = extent(ax, group, px)
                    data = (ax.dataLim.intervalx, ax.dataLim.intervaly)
                changed = False
                for k, name in enumerate(("x", "y")):
                    lim = scene.spec.limits[name]
                    new = reach and wider(lim.margins, data[k], reach[k], [v is None for v in lim.limits])
                    if new:
                        lim.margins, changed = new, True
                if not changed:
                    break
            continue
        lo, hi = ax.dataLim.intervaly
        low, high = sorted(ax.get_ylim())
        if not hi > lo:
            continue
        margins = ((lo - low) / (hi - lo), (high - hi) / (hi - lo))
        for _ in range(8):
            reach = extent(ax, group, px)
            new = reach and wider(margins, (lo, hi), reach[1])
            if not new:
                break
            margins = new
            limits = (lo - margins[0] * (hi - lo), hi + margins[1] * (hi - lo))
            ax.set_ylim(limits[::-1] if ax.yaxis_inverted() else limits)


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
    return [t for t in scene.texts.artists("event texts", curve=c, event=ev) if t.get_va() == va]


EVENT_MARKS = ("event-temperature", "event-heat", "event-word", "event-letter", "event-arrow")  # items 111-115


def warn(settings, cfg):
    """Three or more of items 111-115 on together stack many texts at an event; a plot whose texts need more room
    than the margin cap (a whole data range) is skipped. The figures quoted were measured with event-number and
    curve-count on, from the protocol."""
    on = [key for key in EVENT_MARKS if cfg.mutators.get(key, {}).get("on")]
    if len(on) < 3:
        return []
    return [f"{len(on)} of items 111-115 on together ({', '.join(on)}): the texts stacked at an event may need more "
            f"room than the margin cap (a whole data range), and such plots are skipped (PlotFailed); measured with "
            f"all five on: 21 of 60 plots skipped with up to 15 curves, 7 of 40 with one curve; each alone: 0 of 40"]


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
    scene.on("draw_curves", place)
    scene.on("draw_final", exact)


MUTATOR = Mutator(
    number=115, key="event-arrow", stage="draw", title="Arrow to an event", apply=apply, warn=warn,
    params={"events": Choice(("all", "one per curve")), "kind": Choice(tuple(STYLES)), "side": Choice(tuple(SIDES)),
            "length": FloatRange(lo=0, hi=1, lo_open=True, hi_open=True)},
)
