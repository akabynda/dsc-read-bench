"""Item 111, event-temperature: beside events, on the side each faces, their temperatures are printed in the unit of
the x axis. A peak shows one or more of its start, top and end; a step its start, middle or end. Start and end are the
generator's onset construction (the tangent at the steepest point of the leading edge meets the level before the
event) run in the order of recording and, for the end, in the other order: from the far end of the window, where the
level after the event is the one met first. Top and middle are the right answers peak_C and tg_C; a peak's start is its
onset_C. The axes' margins widen to make room for the texts, as in the item's pictures (a right axis: its y
limits); a plot where one still leaves the frame of its axes after the final layout raises PlotFailed."""
from contextlib import contextmanager

import numpy as np
from matplotlib.transforms import Bbox

from .._bench import generator
from ..mutator import Mutator
from ..params import Choice, IntRange, Subset
from ..scene import PlotFailed
from ..texts import text_beside_event

ROTATIONS = {"horizontal": 0, "vertical": 90}
ROOM_PAD_PT = 3.0   # room left between the texts and the frame, points
MAX_MARGIN = 1.0    # a margin never grows beyond the drawn data's range
LAYOUT_SHARE = 0.85  # the final layout may leave the axes this share of their size when the room is made


def onset_in_order(T, dev, is_step):
    """The generator's onset on an event recorded in the order of T (ascending): a peak's from
    generator.peak_answers; a step's where the tangent at its steepest point meets its level at the start."""
    if not is_step:
        return generator.peak_answers(T, dev)["onset_C"]
    size = np.abs(dev - dev[0])
    slope = np.gradient(size, T)
    i = int(np.argmax(slope))
    return float(T[i] - size[i] / slope[i])


def temperatures(line, ev):
    """°C of a drawn event: start and end in the order of recording of its line, and top (peak) or middle (step)."""
    T, dev = line.fine, ev.profile(line.fine)
    low_side = onset_in_order(T, dev, ev.is_step)                  # met first on heating
    high_side = -onset_in_order(-T[::-1], dev[::-1], ev.is_step)   # met first on cooling
    start, end = (low_side, high_side) if line.direction == "heating" else (high_side, low_side)
    if ev.is_step:
        return {"start": start, "middle": ev.truth["tg_C"], "end": end}
    return {"start": ev.truth["onset_C"], "top": ev.truth["peak_C"], "end": end}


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


def check_inside(fig, artists, what):
    """PlotFailed when a drawn artist leaves the frame of its axes once the layout is final (draw_final)."""
    renderer = fig.canvas.get_renderer()
    for a in artists:
        box = a.get_window_extent(renderer)
        if not a.get_visible() or not is_drawn(box):
            continue
        frame = a.axes.get_window_extent(renderer)
        if box.x0 < frame.x0 or box.x1 > frame.x1 or box.y0 < frame.y0 or box.y1 > frame.y1:
            raise PlotFailed(f"{what} beside an event leaves the frame of its axes")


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
    peak, step = m.draw("peak"), m.draw("step")
    decimals, unit, rotation = m.draw("decimals"), m.draw("unit"), ROTATIONS[m.draw("rotation")]
    chosen = chosen_events(scene, m, which)
    placed = []

    def place(scene, fig, axes):
        u = scene.units
        for c, ev in chosen:
            values = temperatures(c, ev)
            kinds = [step] if ev.is_step else peak
            lines = [scene.number(u.x(values[k]), decimals) + (f" {u.x_unit}" if unit == "yes" else "") for k in kinds]
            placed.append(text_beside_event(scene, c, ev, "\n".join(lines), rotation=rotation))
            m.record("temperatures", kinds, into=ev)
            m.record("values_C", [values[k] for k in kinds], into=ev)
            m.record("text", "\n".join(lines), into=ev)
        make_room(scene, scene.texts.artists("event texts"))
    scene.on("draw_curves", place)
    # registered from draw_labels, the check runs after the draw_final hooks registered before the drawing (item 115
    # moves texts out to its arrows' far ends there)
    scene.on("draw_labels", lambda scene, fig, axes: scene.on(
        "draw_final", lambda scene, fig, axes: check_inside(fig, placed, "a text of item 111")))


MUTATOR = Mutator(
    number=111, key="event-temperature", stage="draw", title="Temperature beside an event", apply=apply, warn=warn,
    params={"peak": Subset(("start", "top", "end")), "step": Choice(("start", "middle", "end")),
            "unit": Choice(("yes", "no")), "decimals": IntRange(lo=0), "events": Choice(("all", "one per curve")),
            "rotation": Choice(tuple(ROTATIONS))},
)
