"""Item 1, event-number: the number of events of each curve is a random integer from [A, B]. With 0, one event is still
drawn, and the baseline and noise take their sizes from its height, but it is not drawn on the curve. With several
events on a plot the core's default rules apply: events side by side with a 5 K margin, low events lifted to 1/5."""
from ..mutator import Mutator
from ..params import IntRange
from ..width_budget import MAX_EVENTS, available_counts


def apply(scene, m):
    for c in scene.curves:
        requested = m.settings["count"]
        allowed = available_counts(scene, c, requested)
        if len(allowed) == requested[1] - requested[0] + 1:
            c.count = m.draw("count")
            continue
        if len(allowed) == allowed[-1] - allowed[0] + 1:
            c.count = m.mutator.params["count"].draw(m.rng, (allowed[0], allowed[-1]))
        else:
            c.count = allowed[int(m.rng.integers(len(allowed)))]
        m.record("count", c.count)


MUTATOR = Mutator(
    number=1, _stream_id=1, key="event-number", stage="events", title="Number of events", apply=apply,
    params={"count": IntRange(lo=0, hi=MAX_EVENTS,
                              check=lambda a, b: None if b >= 1 else f"B = {b} must be at least 1", note="B ≥ 1")},
)
