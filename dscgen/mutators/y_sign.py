"""Item 33, y-sign: every printed number of the vertical axis has the other sign, and the axis runs the other way, so
the numbers grow downward and the drawing stays. It goes through the lines' y_map (v -> -v) and turns
spec.limits["y"].inverted (decisions.md point 20), so the limit columns and event_y are the printed numbers; the label
column y_sign is -1.

The sign is turned after any vertical placement and after item 32's offset: with several curves the placement rule set
when this mutator runs (order 10050, after item 61, every other layout-stage mutator and item 32) is wrapped, and the
maps are wrapped once that rule has placed the curves, so the curves keep their order on the screen; one curve, which
is not placed, is done at once. A branch's map may call its curve's map: each value is turned once, on the outermost
call."""
from ..mutator import Mutator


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
    scene.rules.set("y-sign", "place_vertically", placed)


def apply(scene, m):
    depth = [0]

    def turn(scene):
        for c in scene.curves:
            for line in c.lines:
                if line is c or line.y_map is not None:  # a branch without a map takes its curve's later
                    line.y_map = outermost(line.y_map, lambda y: -y, depth)
    after_placement(scene, turn)
    lim = scene.spec.limits["y"]
    lim.inverted = not lim.inverted  # an axis some other item inverted keeps its look too
    scene.extra["y_sign"] = -1


MUTATOR = Mutator(
    number=33, _stream_id=50, key="y-sign", stage="layout", title="Vertical numbers growing down",
    apply=apply, order=10_050,
    columns=("y_sign",), params={},
)
