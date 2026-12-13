"""Item 57, exo-side: the exo note names the side where heat is given off (exo), the side where it is taken up (endo)
or both. The meaning is the same: "exo up" is "endo down"."""
from ..draw import EXO_SIDES
from ..mutator import Mutator
from ..params import Choice


def apply(scene, m):
    scene.spec.exo.side = m.draw("named")


MUTATOR = Mutator(
    number=57, _stream_id=83, key="exo-side", stage="draw", title="Exo or endo", apply=apply,
    params={"named": Choice(EXO_SIDES)},
)
