"""Item 16, start-hook: an exponential is added at the start of the record, its end, or both (drawn once for the plot).
At its edge it equals ±a·h, h the height of the curve's highest event, and it falls off inward as exp(-|T - T_edge| /
(τ·W)), W the window's width. a and τ are drawn for each curve and each edge, the sign too. The start is the cold edge
on heating and the hot edge on cooling (read from the curve's direction when the curve is built)."""
import numpy as np

from ..mutator import Mutator
from ..params import Choice, FloatRange


class Hooks:
    """A baseline part: the sum of the curve's exponentials. `items` is a list of (end, amplitude, length K)."""

    def __init__(self, curve, items):
        self.curve, self.items = curve, items

    def edge(self, end):
        c = self.curve
        first = c.T[-1] if c.direction == "cooling" else c.T[0]
        last = c.T[0] if c.direction == "cooling" else c.T[-1]
        return first if end == "start" else last

    def __call__(self, T):
        out = np.zeros_like(T, dtype=float)
        for end, amplitude, length in self.items:
            out += amplitude * np.exp(-np.abs(T - self.edge(end)) / length)
        return out


def apply(scene, m):
    ends = m.draw("ends")
    chosen = ("start", "end") if ends == "both" else (ends,)
    for c in scene.curves:
        items = []
        for end in chosen:
            sign = 1 if m.rng.random() < 0.5 else -1
            a = m.draw("size", into=c)
            tau = m.draw("length", into=c)
            m.record("sign", sign, into=c)
            items.append((end, sign * a * c.highest.height, tau * scene.window.width))
        c.baseline_parts.append(Hooks(c, items))


MUTATOR = Mutator(
    number=16, _stream_id=20, key="start-hook", stage="curve", title="Curve leaving at the edge of the record",
    apply=apply,
    params={"ends": Choice(("start", "end", "both")),
            "size": FloatRange(lo=0, lo_open=True),
            "length": FloatRange(lo=0, hi=1, lo_open=True, hi_open=True)},
)
