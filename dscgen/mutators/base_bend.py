"""Item 12, base-bend: the bow of a curved baseline, 0.05 to 0.15 of the highest event's height in the base, is a random
share d from [A, B] of it, up or down. A straight baseline stays straight. The bow is the base quadratic's term
b2 = ±μ·d·h, h the height of the curve's highest event; when that event is a peak wider than 10 K (10 K scaled with the
window's width), μ = (10 / w)², as in the base, otherwise 1."""
from .._bench import generator
from ..mutator import Mutator
from ..params import FloatRange
from ..scene import QuadraticBaseline


def bow_factor(event, window_width):
    """μ: (10 K / w)² for a peak wider than 10 K (the 10 K grows with the window), else 1."""
    if event.is_step:
        return 1.0
    ten = 10 * window_width / generator.WINDOW_K
    w = event.p["width_K"]
    return (ten / w) ** 2 if w > ten else 1.0


def apply(scene, m):
    for c in scene.curves:
        if c.baseline != "curved":
            continue
        part = c.baseline_parts[0]
        assert isinstance(part, QuadraticBaseline), "the core's baseline part is expected first"
        sign = 1 if m.rng.random() < 0.5 else -1
        d = m.draw("bend", into=c)
        m.record("sign", sign, into=c)
        top = c.highest
        part.bow = sign * bow_factor(top, scene.window.width) * d * top.height


MUTATOR = Mutator(
    number=12, _stream_id=16, key="base-bend", stage="curve", title="Bow of the baseline", apply=apply,
    params={"bend": FloatRange(lo=0)},
)
