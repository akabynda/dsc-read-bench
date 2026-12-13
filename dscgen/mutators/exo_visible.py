"""Item 56, exo-visible: where the exo note stands is chosen from the axis label, inside the plot, along the axis,
under the plot, above the top of the axis, and nowhere. Nowhere removes the note from the whole figure."""
from ..draw import EXO_PLACES
from ..mutator import Mutator
from ..params import Choice


def apply(scene, m):
    scene.spec.exo.place = m.draw("place")


MUTATOR = Mutator(
    number=56, _stream_id=81, key="exo-visible", stage="draw", title="Place of the exo note", apply=apply,
    params={"place": Choice(EXO_PLACES)},
)
