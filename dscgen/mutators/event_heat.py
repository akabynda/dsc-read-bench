"""Item 80, event-heat: beside peaks, on the side each faces, its heat is printed in J/g, the right answer dH (the true
ΔH of the event), for example "35.1 J/g". The axes' margins widen to make room for the texts, as in the item's
pictures (a right axis: its y limits); a plot where one still leaves the frame of its axes after the final layout
raises PlotFailed."""
from ..event_texts import ANCHOR_GAP_PT, chosen_events, fit_labels, plan_labels, warn
from ..mutator import Mutator
from ..params import Choice, IntRange
from ..texts import text_beside_event

ROTATIONS = {"horizontal": 0, "vertical": 90}


def apply(scene, m):
    which = m.draw("events")
    decimals, rotation = m.draw("decimals"), ROTATIONS[m.draw("rotation")]
    chosen = chosen_events(scene, m, which, keep=lambda ev: not ev.is_step)
    placed = []

    def place(scene, fig, axes):
        for c, ev in chosen:
            text = f"{scene.number(ev.truth['dH'], decimals)} J/g"
            placed.append(text_beside_event(scene, c, ev, text, gap_pt=ANCHOR_GAP_PT, rotation=rotation))
            m.record("text", text, into=ev)
        fit_labels(scene, placed, m)
    plan_labels(scene, chosen)
    scene.on("draw_curves", place)


MUTATOR = Mutator(
    number=80, _stream_id=112, key="event-heat", stage="draw", title="Heat beside a peak", apply=apply, warn=warn,
    params={"decimals": IntRange(lo=0), "events": Choice(("all", "one per curve")),
            "rotation": Choice(tuple(ROTATIONS))},
)
