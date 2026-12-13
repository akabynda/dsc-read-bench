"""Item 49, tick-direction: the ticks of each axis, major and minor, point out, in or both ways, drawn for each axis of
every axes (an axis shared with an earlier one takes its direction)."""
from ..mutator import Mutator
from ..params import Choice

LAST = 10_000  # order within the draw stage: after the mutators that add axes


def axis_groups(axes, name):
    """[(axes, first axes of its group)]: axes that share their `name` axis form a group."""
    first, out = {}, []
    for ax in axes.values():
        group = next((first[r] for r in first if getattr(ax, f"get_shared_{name}_axes")().joined(ax, r)), ax)
        first[ax] = group
        out.append((ax, group))
    return out


def apply(scene, m):
    chosen = {name: {} for name in ("x", "y")}

    def point(scene, fig, axes):
        for name in ("x", "y"):
            directions = chosen[name]
            for ax, group in axis_groups(scene.axes, name):
                if ax not in axes.values():
                    continue
                if group not in directions:
                    directions[group] = m.draw("direction")
                ax.tick_params(axis=name, which="both", direction=directions[group])
    scene.on_axes_ready(point)


MUTATOR = Mutator(number=49, _stream_id=73, key="tick-direction", stage="draw", title="Direction of the ticks",
                  apply=apply,
                  order=LAST, params={"direction": Choice(("out", "in", "inout"))})
