"""Item 111, font-weight: a non-empty subset of the groups axis labels, tick numbers and curve names is printed bold,
the other texts regular. Set on the text groups before anything is measured."""
from ..mutator import Mutator
from ..params import Subset

GROUPS = ("axis labels", "tick numbers", "curve names")


def apply(scene, m):
    for group in m.draw("groups"):
        scene.texts.style(group, fontweight="bold")


MUTATOR = Mutator(
    shared=True, number=111, _stream_id=146, key="font-weight", stage="draw", title="Bold font", apply=apply,
    params={"groups": Subset(GROUPS)},
)
