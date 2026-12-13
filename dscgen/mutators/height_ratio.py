"""Item 4, height-ratio: events lower than a share r of the highest drawn event of the plot are lifted to r times its
height, with r drawn once per plot from [A, B], 0 < A ≤ B ≤ 1/5, instead of the core's 1/5. Nothing else changes: a
small r leaves a step at its own height next to a peak."""
from ..mutator import Mutator
from ..params import FloatRange
from ..stages import LIFT_RATIO


def apply(scene, m):
    scene.rules.set("height-ratio", "lift_ratio", m.draw("ratio"))


MUTATOR = Mutator(
    number=4, _stream_id=7, key="height-ratio", stage="events", title="Difference of heights", apply=apply,
    params={"ratio": FloatRange(lo=0, lo_open=True, hi=LIFT_RATIO)},
)
