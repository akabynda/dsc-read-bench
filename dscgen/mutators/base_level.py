"""Item 14, base-level: after each peak the curve is shifted up or down by a random share D from [A, B] of the peak's
height h. The shift grows with F(T), the share of the peak's area passed in the order of recording (0 before the peak,
1 after): the baseline gains ±D·h·F(T), so there is no jump. F is the cumulative area of |peak profile| on the truth
grid, from the cold side on heating and from the hot side on cooling (read from the curve's direction when the curve is
built). Steps get no shift: a step already changes the level."""
import numpy as np
from scipy.integrate import cumulative_trapezoid

from ..mutator import Mutator
from ..params import FloatRange


def passed_share(event, fine, direction):
    """F on the truth grid: the share of the event's area (of |profile|) passed by each temperature in the order of
    recording."""
    area = cumulative_trapezoid(np.abs(event.profile(fine)), fine, initial=0.0)
    share = area / area[-1]
    return 1.0 - share if direction == "cooling" else share


class Shift:
    """A baseline part: amplitude · F(T) for one peak, F worked out when first needed, from the event as it is then."""

    def __init__(self, curve, event, amplitude):
        self.curve, self.event, self.amplitude = curve, event, amplitude
        self._share = None

    def share(self):
        c = self.curve
        if self._share is None or self._share[0] != c.direction:
            self._share = (c.direction, passed_share(self.event, c.fine, c.direction))
        return self._share[1]

    def __call__(self, T):
        return self.amplitude * np.interp(T, self.curve.fine, self.share())


def apply(scene, m):
    for c in scene.curves:
        for ev in c.drawn_events:
            if ev.is_step:
                continue
            sign = 1 if m.rng.random() < 0.5 else -1
            d = m.draw("shift", into=ev)
            m.record("sign", sign, into=ev)
            c.baseline_parts.append(Shift(c, ev, sign * d * ev.height))


MUTATOR = Mutator(
    number=14, _stream_id=18, key="base-level", stage="curve", title="Another level after the peak", apply=apply,
    params={"shift": FloatRange(lo=0, hi=1, hi_open=True)},
)
