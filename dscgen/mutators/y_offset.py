"""Item 32, y-offset: one number, ±C·R, is added to every printed number of the vertical axis. C is drawn from [A, B]
for the plot, the sign at random (+ up); R is the height range of everything drawn of the curves: the largest minus the
smallest plotted value of every line of every curve, branches included, once the curves have their vertical places. It
goes through the lines' y_map (decisions.md point 20), so the drawing stays and the limit columns and event_y are the
printed numbers; the label column y_offset holds the number added.

The offset comes after any vertical placement: with several curves the placement rule set when this mutator runs
(order 10049, after item 61 and every other layout-stage mutator) is wrapped, and R is measured and the maps wrapped
once that rule has placed the curves; one curve, which is not placed, is done at once. Item 33 (order 10050) turns the
sign after it. The maps of a branch may call its curve's map: each wrapper adds the offset only on the outermost of
nested calls, so a value gets it once, and R is measured through the maps before they are wrapped."""
import numpy as np

from ..mutator import Mutator
from ..params import FloatRange


def height_range(scene):
    """R: the largest minus the smallest plotted value of every line of every curve, through the maps as they are; a
    branch without a map of its own takes its curve's, as the core gives it later."""
    low, high = np.inf, -np.inf
    for c in scene.curves:
        for line in c.lines:
            y = (line.y_map or c.y_map)(line.noisy)
            low, high = min(low, float(np.nanmin(y))), max(high, float(np.nanmax(y)))
    return high - low


def outermost(old, change, depth):
    """A map that applies change(y) to old's values only when it is not called from inside another map wrapped with
    the same `depth` counter (a branch's map that calls its curve's map): every value is changed once."""
    def new(v):
        depth[0] += 1
        try:
            y = old(v)
        finally:
            depth[0] -= 1
        return change(y) if depth[0] == 0 else y
    return new


def after_placement(scene, change):
    """Run change(scene) once the curves have their vertical places: after the placement rule set now (the core's or
    another item's), inside it; with one curve, which the core does not place, at once."""
    if len(scene.curves) < 2:
        change(scene)
        return
    rule = scene.rules.place_vertically

    def placed(scene):
        name = rule(scene)
        change(scene)
        return name
    scene.rules.set("y-offset", "place_vertically", placed)


def apply(scene, m):
    share = m.draw("offset")
    sign = 1 if m.rng.random() < 0.5 else -1
    m.record("sign", sign)
    depth = [0]

    def add(scene):
        span = height_range(scene)
        offset = float(sign * share * span)
        for c in scene.curves:
            for line in c.lines:
                if line is c or line.y_map is not None:  # a branch without a map takes its curve's later
                    line.y_map = outermost(line.y_map, lambda y: y + offset, depth)
        scene.extra["y_offset"] = offset
        m.record("range", span)
        m.record("y_offset", offset)
    after_placement(scene, add)


MUTATOR = Mutator(
    number=32, _stream_id=49, key="y-offset", stage="layout", title="Offset of the vertical numbers",
    apply=apply, order=10_049,
    columns=("y_offset",),
    params={"offset": FloatRange(lo=0)},
)
