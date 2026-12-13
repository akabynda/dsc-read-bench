"""Item 79, event-temperature: beside events, on the side each faces, their temperatures are printed in the unit of
the x axis. A peak shows one or more of its start, top and end; a step its start, middle or end. Start and end are the
generator's onset construction (the tangent at the steepest point of the leading edge meets the level before the
event) run in the order of recording and, for the end, in the other order: from the far end of the window, where the
level after the event is the one met first. Top and middle are the right answers peak_C and tg_C; a peak's start is its
onset_C. The axes' margins widen to make room for the texts, as in the item's pictures (a right axis: its y
limits); a plot where one still leaves the frame of its axes after the final layout raises PlotFailed."""
import numpy as np

from .._bench import generator
from ..event_texts import check_inside, chosen_events, make_room, warn
from ..mutator import Mutator
from ..params import Choice, IntRange, Subset
from ..texts import text_beside_event

ROTATIONS = {"horizontal": 0, "vertical": 90}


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
    # registered from draw_labels, the check runs after the draw_final hooks registered before the drawing (item 83
    # moves texts out to its arrows' far ends there)
    scene.on("draw_labels", lambda scene, fig, axes: scene.on(
        "draw_final", lambda scene, fig, axes: check_inside(fig, placed, "a text of item 79")))


MUTATOR = Mutator(
    number=79, _stream_id=111, key="event-temperature", stage="draw", title="Temperature beside an event",
    apply=apply, warn=warn,
    params={"peak": Subset(("start", "top", "end")), "step": Choice(("start", "middle", "end")),
            "unit": Choice(("yes", "no")), "decimals": IntRange(lo=0), "events": Choice(("all", "one per curve")),
            "rotation": Choice(tuple(ROTATIONS))},
)
