"""Item 30, x-unit: the unit of the temperature axis, °C or K, is chosen independently of the vertical unit. The
numbers drawn and every temperature column in plot units (axis limits, point places) follow it; the right answers stay
in °C."""
from ..mutator import Mutator
from ..params import Choice


def apply(scene, m):
    unit = m.draw("unit")
    scene.units.x_unit = unit
    scene.spec.xlabel.unit = unit


MUTATOR = Mutator(
    number=30, _stream_id=46, key="x-unit", stage="layout", title="Unit of temperature", apply=apply,
    params={"unit": Choice(("°C", "K"))},
)
