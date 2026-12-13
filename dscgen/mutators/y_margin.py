"""Item 53, y-margin: the vertical axis reaches below the lowest point of the drawn data and above the highest by shares
of their height range, drawn from [A, B] for the bottom and for the top (0.05 each in the base, matplotlib's margin).
Set at the draw stage as the margins of spec.limits["y"]; on an inverted axis (item 33) the top of the plot is the
low end of the numbers."""
from ..mutator import Mutator
from ..params import FloatRange


def apply(scene, m):
    below, above = m.draw("margin"), m.draw("margin")  # on the screen: under the curves, over them
    lim = scene.spec.limits["y"]
    lim.margins = (above, below) if lim.inverted else (below, above)


MUTATOR = Mutator(
    number=53, _stream_id=78, key="y-margin", stage="draw", title="Margins above and below the curves", apply=apply,
    params={"margin": FloatRange(lo=0)},
)
