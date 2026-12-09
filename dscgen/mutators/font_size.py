"""Item 145, font-size: the size of the letters, in points, drawn from [A, B] separately for the axis labels, the tick
numbers, the curve names, the title and the other texts (event texts, corner texts, other). Set on the text groups before
anything is measured; the title also through spec.title_kw, which its wrapping measures with."""
from ..mutator import Mutator
from ..params import FloatRange

KINDS = (("axis labels",), ("tick numbers",), ("curve names",), ("title",), ("event texts", "corner texts", "other"))


def apply(scene, m):
    for groups in KINDS:
        size = m.draw("size")
        for group in groups:
            scene.texts.style(group, fontsize=size)
        if groups == ("title",):
            scene.spec.title_kw["fontsize"] = size


MUTATOR = Mutator(
    number=145, key="font-size", stage="draw", title="Font size", apply=apply,
    params={"size": FloatRange(lo=0, lo_open=True)},
)
