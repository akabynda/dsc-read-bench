"""Item 36, y-name: the name of the quantity on the vertical axis, "Heat flow" in the base, is chosen from a list."""
from ..mutator import Mutator
from ..params import Choice


def apply(scene, m):
    scene.spec.ylabel.name = m.draw("name")


MUTATOR = Mutator(
    number=36, _stream_id=54, key="y-name", stage="draw", title="Words of the vertical label", apply=apply,
    params={"name": Choice(("Heat flow", "Heat Flow", "DSC", "Power", "dq/dt", "Normalized heat flow"))},
)
