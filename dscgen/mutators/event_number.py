"""Item 1, event-number: the number of events of each curve is a random integer from [A, B]. With 0, one event is still
drawn, and the baseline and noise take their sizes from its height, but it is not drawn on the curve. With several
events on a plot the core's default rules apply: events side by side with a 5 K margin, low events lifted to 1/5."""
from ..mutator import Mutator
from ..params import IntRange

MAX_EVENTS = 8  # the most events on one curve in the author's survey of 198 panels from papers


def apply(scene, m):
    for c in scene.curves:
        c.count = m.draw("count")


MUTATOR = Mutator(
    number=1, _stream_id=1, key="event-number", stage="events", title="Number of events", apply=apply,
    params={"count": IntRange(lo=0, hi=MAX_EVENTS,
                              check=lambda a, b: None if b >= 1 else f"B = {b} must be at least 1", note="B ≥ 1")},
)
