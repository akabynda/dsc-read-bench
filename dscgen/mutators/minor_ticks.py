"""Item 48, minor-ticks: between each two neighbouring major ticks of an axis stand n minor ticks, n drawn from [A, B]
for each axis of every axes (an axis shared with an earlier one takes its n); 0 leaves none, also where the style
draws them. matplotlib's AutoMinorLocator with n + 1 divisions places them."""
from matplotlib.ticker import AutoMinorLocator, NullLocator

from ..mutator import Mutator
from ..params import IntRange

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

    def place(scene, fig, axes):
        for name in ("x", "y"):
            counts = chosen[name]
            for ax, group in axis_groups(scene.axes, name):
                if ax not in axes.values():
                    continue
                axis = getattr(ax, f"{name}axis")
                if isinstance(axis.get_major_locator(), NullLocator):
                    continue
                if group not in counts:
                    counts[group] = m.draw("minor")
                n = counts[group]
                axis.set_minor_locator(AutoMinorLocator(n + 1) if n else NullLocator())
    scene.on_axes_ready(place)


MUTATOR = Mutator(number=48, _stream_id=72, key="minor-ticks", stage="draw", title="Minor ticks",
                  apply=apply, order=LAST,
                  params={"minor": IntRange(lo=0)})
