"""Item 5, signal-strength: the finished curves of the plot, events, baseline and noise together, are multiplied by one
random factor Ω from [A, B], 0 < A ≤ B, and so are the numbers on the vertical axis. The right answers follow the
drawn curves: ΔH and every value in plot units are Ω times larger; temperatures stay."""
from ..mutator import Mutator
from ..params import FloatRange


def scaled(y_map, factor):
    return lambda v: y_map(v) * factor


def apply(scene, m):
    factor = m.draw("factor")
    for c in scene.curves:
        c.y_map = scaled(c.y_map, factor)  # lines, points and event_y all reach plot units through y_map
        for line in c.lines:
            for ev in line.drawn_events:
                if ev.truth["dH"] is not None:
                    ev.truth["dH"] *= factor


MUTATOR = Mutator(
    number=5, _stream_id=8, key="signal-strength", stage="layout", title="Signal strength", apply=apply,
    params={"factor": FloatRange(lo=0, lo_open=True)},
)
