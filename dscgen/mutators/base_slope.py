"""Item 11, base-slope: the tilt of a sloped or curved baseline, 0.1 to 0.5 of the highest event's height in the base,
is a random share s from [A, B] of it, up or down at the right edge. A flat baseline stays flat. The slope is the base
quadratic's linear term, b1 = ±s·h with h the height of the curve's highest event."""
from ..mutator import Mutator
from ..params import FloatRange
from ..scene import QuadraticBaseline


def apply(scene, m):
    for c in scene.curves:
        if c.baseline == "flat":
            continue
        part = c.baseline_parts[0]
        assert isinstance(part, QuadraticBaseline), "the core's baseline part is expected first"
        sign = 1 if m.rng.random() < 0.5 else -1
        s = m.draw("slope", into=c)
        m.record("sign", sign, into=c)
        part.slope = sign * s * c.highest.height


MUTATOR = Mutator(
    number=11, _stream_id=15, key="base-slope", stage="curve", title="Slope of the baseline", apply=apply,
    params={"slope": FloatRange(lo=0)},
)
