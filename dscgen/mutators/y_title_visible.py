"""Item 38, y-title-visible: what the vertical axis label holds is chosen from name and unit, name only, and nothing.
The exo note stays where the label was, so "nothing" leaves it alone in the label (or no label at all when the note is
placed elsewhere or nowhere). The label column `y_label_shows` holds the option; `y_unit` stays the unit of the
numbers."""
from ..mutator import Mutator
from ..params import Choice

SHOWN = ("name and unit", "name only", "nothing")


def apply(scene, m):
    shown = m.draw("shown")
    scene.extra["y_label_shows"] = shown  # label column: what the vertical label drew; empty when this is off
    label = scene.spec.ylabel
    if shown != "name and unit":
        label.unit = None
    if shown == "nothing":
        label.name = None


MUTATOR = Mutator(
    number=38, _stream_id=56, key="y-title-visible", stage="draw", title="What the vertical label holds", apply=apply,
    params={"shown": Choice(SHOWN)}, columns=("y_label_shows",),
)
