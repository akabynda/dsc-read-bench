"""Item 60, curve-count: the number of curves on one pair of axes is a random integer from [A, B]. With several curves
the core's default rules apply (gen_multi.py): names continue in order (Sample D, Sample E), and with distinct colors
each curve beyond the palette takes a random color from it."""
from ..mutator import Mutator
from ..params import IntRange


def apply(scene, m):
    scene.n_curves = m.draw("count")


MUTATOR = Mutator(
    number=60, _stream_id=87, key="curve-count", stage="plot", title="Number of curves", apply=apply,
    params={"count": IntRange(lo=1)},
)
