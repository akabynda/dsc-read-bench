"""Item 54, cut-tip: the top or bottom edge of the frame (on the screen) cuts the curves. On that side y1 is the
farthest point of the drawn curve lines of the main axes and y0 the median of the line that holds it; the edge is at
y0 + U·(y1 − y0), U drawn from [A, B], 1/2 < A ≤ B < 1, with no margin on that side. Everything beyond is cut off by
the frame; events whose points lie there keep their label rows, with inside_box False. Set at the draw stage as the
limit of that side in spec.limits["y"], its `cut` marked; on an inverted axis (item 33) the top is the low end."""
import numpy as np

from ..mutator import Mutator
from ..params import Choice, FloatRange


def edge(lines, share, high):
    """The edge on the numbers' high side (`high`) or low side: share of the way from the median of the line holding
    the farthest point on that side to that point. `lines` are the y arrays of the drawn lines (NaN for gaps)."""
    far = np.nanmax if high else np.nanmin
    y = (max if high else min)(lines, key=far)
    y1, y0 = far(y), np.nanmedian(y)
    return float(y0 + share * (y1 - y0))


def apply(scene, m):
    share, side = m.draw("share"), m.draw("side")
    lim = scene.spec.limits["y"]
    high = (side == "top") != lim.inverted  # the screen's top is the numbers' high end unless the axis is inverted
    lines = [np.asarray(line.y, float) for line in scene.spec.lines if line.curve is not None and line.axes == "main"]
    if not lines:  # every curve on another axes: nothing to cut on the main one
        return
    at = edge(lines, share, high)
    lim.limits = (lim.limits[0], at) if high else (at, lim.limits[1])
    lim.cut = tuple(sorted({*lim.cut, "high" if high else "low"}))
    m.record("edge", at)


MUTATOR = Mutator(
    number=54, _stream_id=79, key="cut-tip", stage="draw", title="Curve cut by the frame", apply=apply,
    params={"share": FloatRange(lo=0.5, hi=1, lo_open=True, hi_open=True), "side": Choice(("top", "bottom"))},
)
