"""Item 31, y-unit: the unit of the vertical axis is chosen from W/g, mW/mg, mW, µV/mg and a.u. W/g and mW/mg draw the
curve itself (1 W/g is 1 mW/mg), mW draws it times each curve's own sample mass, µV/mg and a.u. draw every curve times
one factor λ from [A, B], 0 < A ≤ B. The numbers on the axis, its limits and the plot-unit columns follow; ΔH stays in
J/g."""
from ..mutator import Mutator
from ..params import Choice, FloatRange

UNITS = ("W/g", "mW/mg", "mW", "µV/mg", "a.u.")
SCALED = ("µV/mg", "a.u.")


def apply(scene, m):
    unit = m.draw("unit")
    u = scene.units
    u.y_unit = scene.spec.ylabel.unit = unit
    u.per_mass = unit == "mW"
    u.y_factor = m.draw("factor") if unit in SCALED else 1.0


MUTATOR = Mutator(
    number=31, _stream_id=47, key="y-unit", stage="layout", title="Unit of heat flow", apply=apply,
    params={"unit": Choice(UNITS), "factor": FloatRange(lo=0, lo_open=True)},
)
