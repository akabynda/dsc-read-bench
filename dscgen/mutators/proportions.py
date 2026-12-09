"""Item 149, proportions: the figure's width to height ratio is drawn from [A, B] and the area stays that of the look."""
from ..mutator import Mutator
from ..params import FloatRange


def apply(scene, m):
    width, height = scene.spec.figsize
    ratio = m.draw("ratio")
    area = width * height
    scene.spec.figsize = ((area * ratio) ** 0.5, (area / ratio) ** 0.5)


MUTATOR = Mutator(
    number=149, key="proportions", stage="draw", title="Proportions of the plot", apply=apply,
    params={"ratio": FloatRange(lo=0, lo_open=True)},
)
