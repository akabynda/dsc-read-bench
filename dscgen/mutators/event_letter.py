"""Item 82, event-letter: beside every event, on the side it faces, stands a sign of one kind drawn for the plot:
capital letters A-Z, small letters a-z, numbers 1-20, roman numbers I-XX or greek letters α-ω. Each curve's events
take different signs of that kind at random. The axes' margins widen to make room for the signs, as in the item's
pictures (a right axis: its y limits); a plot where one still leaves the frame of its axes after the final layout
raises PlotFailed."""
from ..event_texts import ANCHOR_GAP_PT, fit_labels, plan_labels, warn
from ..mutator import Mutator
from ..params import Choice
from ..scene import PlotFailed
from ..texts import text_beside_event

ROMAN = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X",
         "XI", "XII", "XIII", "XIV", "XV", "XVI", "XVII", "XVIII", "XIX", "XX")
SIGNS = {"capital letters": tuple(chr(c) for c in range(ord("A"), ord("Z") + 1)),
         "small letters": tuple(chr(c) for c in range(ord("a"), ord("z") + 1)),
         "numbers": tuple(str(k) for k in range(1, 21)),
         "roman numbers": ROMAN,
         "greek letters": tuple("αβγδεζηθικλμνξοπρστυφχψω")}  # the 24 small letters, without the final ς


def apply(scene, m):
    signs = SIGNS[m.draw("kind")]
    chosen = []
    for c in scene.curves:
        events = [(line, ev) for line in c.lines for ev in line.drawn_events]
        if len(events) > len(signs):
            raise PlotFailed("not enough distinct event signs for a curve and its branches")
        picks = m.rng.choice(len(signs), len(events), replace=False) if events else []
        chosen += [(line, ev, signs[int(k)]) for (line, ev), k in zip(events, picks)]
    placed = []

    def place(scene, fig, axes):
        for c, ev, sign in chosen:
            placed.append(text_beside_event(scene, c, ev, sign, gap_pt=ANCHOR_GAP_PT))
            m.record("text", sign, into=ev)
        fit_labels(scene, placed)
    plan_labels(scene, chosen)
    scene.on("draw_curves", place)


MUTATOR = Mutator(
    number=82, _stream_id=114, key="event-letter", stage="draw", title="Letter or number beside an event",
    apply=apply, warn=warn,
    params={"kind": Choice(tuple(SIGNS))},
)
