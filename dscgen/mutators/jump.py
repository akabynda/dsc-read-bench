"""Item 17, jump: each curve gets n random vertical jumps, n an integer from [A, B]. A jump is at a place T_s drawn
uniformly over the whole record, has size ±J·h (J from [A, B], h the height of the curve's highest event,
the sign random) and applies to the points recorded after T_s (the colder ones on cooling, read from the curve's
direction when the curve is built). After the jump the curve either stays at the new level, or returns to the old one
as exp(-|T - T_s| / (τ·W)), W the window's width, τ from [A, B]. Each jump has its own place, size, sign and kind."""
import numpy as np

from ..mutator import Mutator
from ..params import Choice, FloatRange, IntRange


class Jumps:
    """A baseline part: the sum of the curve's jumps. `items` is a list of (T_s, amplitude, length K or None)."""

    def __init__(self, curve, items):
        self.curve, self.items = curve, items

    def __call__(self, T):
        out = np.zeros_like(T, dtype=float)
        cooling = self.curve.direction == "cooling"
        for t_s, amplitude, length in self.items:
            r = np.ones_like(out) if length is None else np.exp(-np.abs(T - t_s) / length)
            out += amplitude * np.where(T <= t_s if cooling else T >= t_s, r, 0.0)
        return out


def apply(scene, m):
    w = scene.window
    for c in scene.curves:
        items = []
        for _ in range(m.draw("count", into=c)):
            t_s = float(m.rng.uniform(c.T[0], c.T[-1]))
            # An endpoint draw (including rounding) still needs a sample on either side.
            if t_s == c.T[0] or t_s == c.T[-1]:
                t_s = float(np.nextafter(t_s, c.T[-1] if t_s == c.T[0] else c.T[0]))
            sign = 1 if m.rng.random() < 0.5 else -1
            j = m.draw("size", into=c)
            after = m.draw("after", into=c)
            tau = m.draw("length", into=c) if after == "returns" else None
            m.record("place_C", t_s, into=c)
            m.record("sign", sign, into=c)
            items.append((t_s, sign * j * c.highest.height, None if tau is None else tau * w.width))
        c.baseline_parts.append(Jumps(c, items))


MUTATOR = Mutator(
    number=17, _stream_id=22, key="jump", stage="curve", title="Jumps of the curve", apply=apply,
    order=10_002,  # after record-step (21) and curve-left-end (25) set the final grid
    params={"count": IntRange(lo=1),
            "size": FloatRange(lo=0, lo_open=True),
            "after": Choice(("stays", "returns")),
            "length": FloatRange(lo=0, hi=1, lo_open=True, hi_open=True)},
)
