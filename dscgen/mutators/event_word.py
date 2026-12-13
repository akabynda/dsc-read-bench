"""Item 81, event-word: beside events, on the side each faces, stands the word for its type: a melting peak "melting"
or "Tm", a crystallization peak "crystallization" or "Tc", a step "glass transition" or "Tg", each spelling drawn once
for the plot. A peak on a curve recorded on cooling takes the crystallization word. The axes' margins widen to make
room for the words, as in the item's pictures (a right axis: its y limits); a plot where one still leaves the frame
of its axes after the final layout raises PlotFailed."""
from ..event_texts import ANCHOR_GAP_PT, chosen_events, fit_labels, plan_labels, warn
from ..mutator import Mutator
from ..params import Choice
from ..texts import text_beside_event

ROTATIONS = {"horizontal": 0, "vertical": 90}


def word_kind(curve, ev):
    """Which word an event takes: "step", or the peak's type; on cooling a peak is a crystallization."""
    if ev.is_step:
        return "step"
    return "crystallization" if curve.direction == "cooling" else ev.kind


def apply(scene, m):
    which = m.draw("events")
    words = {"melting": m.draw("melting"), "crystallization": m.draw("crystallization"), "step": m.draw("step")}
    rotation = ROTATIONS[m.draw("rotation")]
    chosen = chosen_events(scene, m, which)
    placed = []

    def place(scene, fig, axes):
        for c, ev in chosen:
            word = words[word_kind(c, ev)]
            placed.append(text_beside_event(scene, c, ev, word, gap_pt=ANCHOR_GAP_PT, rotation=rotation))
            m.record("text", word, into=ev)
        fit_labels(scene, placed, m, [(word_kind(c, ev), ev) for c, ev in chosen])
    plan_labels(scene, chosen)
    scene.on("draw_curves", place)


MUTATOR = Mutator(
    number=81, _stream_id=113, key="event-word", stage="draw", title="Word beside an event", apply=apply, warn=warn,
    params={"melting": Choice(("melting", "Tm")), "crystallization": Choice(("crystallization", "Tc")),
            "step": Choice(("glass transition", "Tg")), "events": Choice(("all", "one per curve")),
            "rotation": Choice(tuple(ROTATIONS))},
)
