"""Item 37, x-name: the name of the quantity on the horizontal axis, "Temperature" in the base, is chosen from a list."""
from ..mutator import Mutator
from ..params import Choice


def apply(scene, m):
    scene.spec.xlabel.name = m.draw("name")


MUTATOR = Mutator(
    number=37, _stream_id=55, key="x-name", stage="draw", title="Words of the horizontal label", apply=apply,
    params={"name": Choice(("Temperature", "Temp.", "T", "Sample temperature"))},
)
