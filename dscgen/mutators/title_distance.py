"""Item 43, title-distance: the distance from each axis' numbers to its label, in points. The core applies the
distances after tight_layout, expands panel gaps and grows the canvas by the whole tight box without scaling axes.
A negative distance lets a label overlap the numbers."""
from ..mutator import Mutator
from ..params import FloatRange


def apply(scene, m):
    scene.spec.labelpad = (m.draw("distance"), m.draw("distance"))


MUTATOR = Mutator(
    number=43, _stream_id=63, key="title-distance", stage="draw", title="Distance from the numbers to the label",
    apply=apply,
    params={"distance": FloatRange()},
)
