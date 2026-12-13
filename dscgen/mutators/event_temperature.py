"""Item 79, event-temperature: beside events, on the side each faces, their temperatures are printed in the unit of
the x axis. A peak shows one or more of its start, top and end; a step its start, middle or end. Start and end are the
generator's onset construction run from each side of a peak, or the intersections of the same step tangent
with its two levels. Top and middle are the right answers peak_C and tg_C; a peak's start is its
onset_C. The axes' margins widen to make room for the texts, as in the item's pictures (a right axis: its y
limits); a plot where one still leaves the frame of its axes after the final layout raises PlotFailed."""
from ..boundaries import temperatures
from ..event_texts import ANCHOR_GAP_PT, chosen_events, fit_labels, plan_labels, warn
from ..mutator import Mutator
from ..params import Choice, IntRange, Subset
from ..scene import PlotFailed
from ..texts import text_beside_event

ROTATIONS = {"horizontal": 0, "vertical": 90}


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
            if any(values[k] is None for k in kinds):
                raise PlotFailed("item 79 cannot label an undefined tangent intersection")
            lines = [scene.number(u.x(values[k]), decimals) + (f" {u.x_unit}" if unit == "yes" else "") for k in kinds]
            placed.append(text_beside_event(scene, c, ev, "\n".join(lines), gap_pt=ANCHOR_GAP_PT, rotation=rotation))
            m.record("temperatures", kinds, into=ev)
            m.record("values_C", [values[k] for k in kinds], into=ev)
            m.record("text", "\n".join(lines), into=ev)
        fit_labels(scene, placed, m)
    plan_labels(scene, chosen)
    scene.on("draw_curves", place)


MUTATOR = Mutator(
    number=79, _stream_id=111, key="event-temperature", stage="draw", title="Temperature beside an event",
    apply=apply, warn=warn,
    params={"peak": Subset(("start", "top", "end")), "step": Choice(("start", "middle", "end")),
            "unit": Choice(("yes", "no")), "decimals": IntRange(lo=0), "events": Choice(("all", "one per curve")),
            "rotation": Choice(tuple(ROTATIONS))},
)
