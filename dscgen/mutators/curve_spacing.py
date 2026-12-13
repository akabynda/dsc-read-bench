"""Item 61, curve-spacing: with several curves, the core's vertical placement (steps of 0, 0.4 or 1.05 of the widest
range) is replaced. The curves are put one above another in a random order, and the chosen point of each (the middle
between its top and bottom, or its left or right end on the noise-free curve) stands s·R above the same point of the
curve below it, where R is the largest top-to-bottom range of the curves and s is drawn from [A, B], one for the plot
or one per pair of neighbours. As the core's rule does, it sets each curve's shift in W/g: heights are measured in the
plot's units through scene.units.y(v + shift, mass), and an offset in those units is divided by the units' scale of
the curve. Wrappers of y_map (a factor, an offset or a sign of the printed numbers) then apply to the placed curves;
the lowest curve stays where it was drawn."""
import numpy as np

from ..mutator import Mutator
from ..params import Choice, FloatRange

ANCHORS = ("middle", "left end", "right end")
SCOPES = ("one for all", "per pair")


def in_units(scene, c, v):
    """W/g of curve c in the plot's units, with its shift and sample mass, as the core's y_map writes them."""
    return scene.units.y(v + c.shift, c.mass_mg)


def anchor_height(scene, c, anchor):
    """The height of the curve's chosen point, in the plot's units: the middle between its top and bottom, or the
    noise-free curve at its left or right end on the screen."""
    if anchor == "middle":
        y = in_units(scene, c, c.noisy)
        return (np.nanmax(y) + np.nanmin(y)) / 2
    left = 0 if not scene.spec.limits["x"].inverted else -1  # T ascends, and so does x unless the axis is inverted
    i = left if anchor == "left end" else -1 - left
    return float(in_units(scene, c, c.clean[[i]])[0])


def place(scene, m, anchor, order, s):
    """The placement rule: each curve's shift, W/g; returns the name for the layout column."""
    R = max(np.nanmax(y) - np.nanmin(y) for y in (in_units(scene, c, c.noisy) for c in scene.curves))
    m.record("range", float(R))
    level = None
    for k, i in enumerate(order):
        c = scene.curves[i]
        height = anchor_height(scene, c, anchor)
        level = height if k == 0 else level + s[k - 1] * R
        offset = float(level - height)
        scale = scene.units.y(1.0, c.mass_mg) - scene.units.y(0.0, c.mass_mg)  # plot units per W/g
        c.shift += offset / scale
        m.record("offset", offset, into=c)
    return f"spaced by {anchor}"


def apply(scene, m):
    n = len(scene.curves)
    if n < 2:  # a rule for several curves
        scene.info["curve-spacing"] = "requires at least two curves"
        return
    anchor = m.draw("anchor")
    order = [int(i) for i in m.rng.permutation(n)]  # curve indices from the bottom up
    m.record("order", order)
    scope = m.draw("scope")
    s = [m.draw("distance")] * (n - 1) if scope == "one for all" else [m.draw("distance") for _ in range(n - 1)]

    def space_curves(scene):
        return place(scene, m, anchor, order, s)
    scene.rules.set("curve-spacing", "place_vertically", space_curves)


MUTATOR = Mutator(
    number=61, _stream_id=88, key="curve-spacing", stage="layout", title="Vertical spacing of curves", apply=apply,
    params={"distance": FloatRange(lo=0), "scope": Choice(SCOPES), "anchor": Choice(ANCHORS)},
)
