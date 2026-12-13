"""Item 15, base-kink: after each peak the baseline has another slope. A straight line ±B·h·x/W is added, multiplied by
F(T), the share of the peak's area passed in the order of recording: x is the distance from the peak's top along the
recording (negative before it, so a peak's top is where the line is 0), h the peak's height, W the window's width, B a
random number from [A, B] drawn for each peak. F is the cumulative area of |peak profile| on the truth grid, from the
cold side on heating and from the hot side on cooling (read from the curve's direction when the curve is built). Steps
get none."""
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


class Kink:
    """A baseline part: amplitude · F(T) · x / W for one peak, F and the peak's top (the argmax of |profile| on the truth
    grid, as the right answers find it) worked out when first needed, from the event as it is then."""

    def __init__(self, curve, event, amplitude, width):
        self.curve, self.event, self.amplitude, self.width = curve, event, amplitude, width
        self._cached = None

    def _state(self):
        c = self.curve
        if self._cached is None or self._cached[0] != c.direction:
            top = c.fine[np.argmax(np.abs(self.event.profile(c.fine)))]
            self._cached = (c.direction, passed_share(self.event, c.fine, c.direction), top)
        return self._cached

    def __call__(self, T):
        c = self.curve
        direction, share, top = self._state()
        x = top - T if direction == "cooling" else T - top
        return self.amplitude * np.interp(T, c.fine, share) * x / self.width


def apply(scene, m):
    for c in scene.curves:
        for ev in c.drawn_events:
            if ev.is_step:
                continue
            sign = 1 if m.rng.random() < 0.5 else -1
            b = m.draw("kink", into=ev)
            m.record("sign", sign, into=ev)
            c.baseline_parts.append(Kink(c, ev, sign * b * ev.height, scene.window.width))


MUTATOR = Mutator(
    number=15, _stream_id=19, key="base-kink", stage="curve", title="Another slope after the peak", apply=apply,
    params={"kink": FloatRange(lo=0)},
)
