"""Item 87, rate-text: the scan rate is written inside the axes, once or at each curve. Once: in a corner not taken
by another text block (the legend, corner texts), else in any corner, at random; with different rates all of them in
curve order, one number if they are all equal, as the title lists them. At each curve: its own rate at its start of
recording (text_at_curve: the left end on heating, the right end on cooling). Rates are written with "g", in the
plot's number style, followed by the unit drawn for the plot."""
from ..mutator import Mutator
from ..params import Choice
from ..texts import free_corner, text_at_curve, text_in_corner

PLACES = ("once in a corner", "at each curve")
FORMS = ("K/min", "°C/min", "°C min⁻¹")


def apply(scene, m):
    where, unit = m.draw("place"), m.draw("form")

    def place(scene, fig, axes):
        style = scene.spec.numbers
        if where == "once in a corner":
            rates = [c.rate_K_per_min for c in scene.curves]
            shown = rates if len(set(rates)) > 1 else rates[:1]
            text = f"{style.list_separator.join(style.format(r, 'g') for r in shown)} {unit}"
            corner = free_corner(scene, m.rng)
            text_in_corner(scene, text, corner, curve=scene.curves[0] if len(scene.curves) == 1 else None)
            m.record("corner", corner)
            m.record("text", text)
            return
        for c in scene.curves:
            if c.handle is None:
                continue
            text = f"{style.format(c.rate_K_per_min, 'g')} {unit}"
            text_at_curve(scene, c, text, "start", group="other")
            m.record("text", text, into=c)
    scene.on("draw_curves", place)


MUTATOR = Mutator(
    number=87, _stream_id=121, key="rate-text", stage="draw", title="Rate inside the axes", apply=apply,
    params={"place": Choice(PLACES), "form": Choice(FORMS)},
)
