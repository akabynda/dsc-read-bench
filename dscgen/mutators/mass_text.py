"""Item 86, mass-text: the sample mass is written inside the axes, in a corner not taken by another text block (the
legend, corner texts), else in any corner, at random. With several curves their masses stand in curve order in one
text, as the title lists them: written as str() writes them, in the plot's number style ("5,2; 7,1 mg" with a decimal
comma). The text is one of three forms drawn for the plot."""
from ..mutator import Mutator
from ..params import Choice
from ..texts import free_corner, text_in_corner

FORMS = ("{m} mg", "m = {m} mg", "Sample mass: {m} mg")


def apply(scene, m):
    form = m.draw("form")

    def place(scene, fig, axes):
        style = scene.spec.numbers
        text = form.replace("{m}", style.list_separator.join(style.format(c.mass_mg) for c in scene.curves))
        corner = free_corner(scene, m.rng)
        owner = scene.curves[0] if len(scene.curves) == 1 else None  # several masses: the plot's, no one curve's
        text_in_corner(scene, text, corner, curve=owner)
        m.record("corner", corner)
        m.record("text", text)
    scene.on("draw_curves", place)


MUTATOR = Mutator(
    number=86, _stream_id=120, key="mass-text", stage="draw", title="Mass inside the axes", apply=apply,
    params={"form": Choice(FORMS)},
)
