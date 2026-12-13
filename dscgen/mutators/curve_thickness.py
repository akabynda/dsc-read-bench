"""Item 65, curve-thickness: the line width of the curves, a lone curve too, is drawn from [A, B] points, one for all
curves or one per curve, in place of the look's width (0.8, 1.2 or 1.6). It goes into the curve's line keywords, which
its branches copy."""
from ..mutator import Mutator
from ..params import Choice, FloatRange

SCOPES = ("one for all", "per curve")


def apply(scene, m):
    one = m.draw("width") if m.draw("scope") == "one for all" else None
    for c in scene.curves:
        c.line_kw["lw"] = one if one is not None else m.draw("width")  # the core's key: an alias would clash


MUTATOR = Mutator(
    number=65, _stream_id=96, key="curve-thickness", stage="layout", title="Thickness of curves", apply=apply,
    params={"width": FloatRange(lo=0, lo_open=True), "scope": Choice(SCOPES)},
)
