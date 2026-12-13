"""Item 42, y-title-turn: the way the vertical axis label runs, bottom to top in the base, is chosen from bottom to top,
top to bottom and horizontal. A horizontal label is broken into lines after each comma and at 12 characters, beside the
numbers. The exo note in the label turns with it (arrows and signs follow the way the text runs)."""
from ..axes import break_lines
from ..draw import fit_y_label
from ..mutator import Mutator
from ..params import Choice

TURNS = {"bottom to top": 90, "top to bottom": 270, "horizontal": 0}


def apply(scene, m):
    rotation = TURNS[m.draw("turn")]
    scene.spec.ylabel.rotation = rotation

    def set_up(scene, fig, axes):
        label = axes["main"].yaxis.label
        if rotation == 0 and label.get_text():
            label.set_text(break_lines(label.get_text()))
            label.set_multialignment("center")
        fit_y_label(label)
    scene.on("draw_labels", set_up)


MUTATOR = Mutator(
    number=42, _stream_id=62, key="y-title-turn", stage="draw", title="Turn of the vertical label", apply=apply,
    params={"turn": Choice(tuple(TURNS))},
)
