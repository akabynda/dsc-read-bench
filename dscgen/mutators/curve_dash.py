"""Item 64, curve-dash: each curve, a lone one too, is drawn with a dash pattern drawn for it from a list (solid, dashed,
dotted, dash-dot). The pattern goes into the curve's line keywords, which its branches copy."""
from ..mutator import Mutator
from ..params import Choice

LINES = {"solid": "-", "dashed": "--", "dotted": ":", "dash-dot": "-."}


def apply(scene, m):
    for c in scene.curves:
        c.line_kw["linestyle"] = LINES[m.draw("line")]


MUTATOR = Mutator(
    number=64, _stream_id=95, key="curve-dash", stage="layout", title="Dash of lines", apply=apply,
    params={"line": Choice(tuple(LINES))},
)
