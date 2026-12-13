"""Item 39, unit-separator: what separates the unit from the name in an axis label, round brackets in the base, is
chosen from round brackets, square brackets, a slash, a comma and the word "in", the same on every axis."""
from ..mutator import Mutator
from ..params import Choice

TEMPLATES = {"round brackets": "{name} ({unit})", "square brackets": "{name} [{unit}]", "slash": "{name}/{unit}",
             "comma": "{name}, {unit}", "word in": "{name} in {unit}"}


def apply(scene, m):
    template = TEMPLATES[m.draw("sign")]
    scene.spec.xlabel.template = scene.spec.ylabel.template = template


MUTATOR = Mutator(
    number=39, _stream_id=57, key="unit-separator", stage="draw", title="Sign before the unit", apply=apply,
    params={"sign": Choice(tuple(TEMPLATES))},
)
