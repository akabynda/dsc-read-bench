"""Item 47, tick-start: on each axis of every axes, every tick is moved by a share of the step drawn from `shift`. The
step is the one the axis's locator gives (a round step from tick-step, or matplotlib's own); ShiftedLocator wraps that
locator, so the ticks follow it whatever the axes' size. The numbers printed are the ticks' new places."""
import numpy as np
from matplotlib.ticker import Locator, NullLocator

from ..mutator import Mutator
from ..numbers import tick_precision
from ..params import Choice

LAST = 10_000  # order within the draw stage: after the mutators that add axes


class ShiftedLocator(Locator):
    """The ticks of `base`, each moved by `share` of the step; a tick one step lower is added so that none is missing at
    the low end."""

    def __init__(self, base, share):
        self.base, self.share = base, share

    def set_axis(self, axis):
        super().set_axis(axis)
        self.base.set_axis(axis)

    def tick_values(self, vmin, vmax):
        locs = np.asarray(self.base.tick_values(vmin, vmax), float)
        if len(locs) < 2:
            return locs
        step = locs[1] - locs[0]
        return np.concatenate([[locs[0] + (self.share - 1) * step], locs + self.share * step])

    def __call__(self):
        return self.tick_values(*self.axis.get_view_interval())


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

    def shift(scene, fig, axes):
        for name in ("x", "y"):
            shares = chosen[name]
            for ax, group in axis_groups(scene.axes, name):
                if ax not in axes.values():
                    continue
                axis = getattr(ax, f"{name}axis")
                if isinstance(axis.get_major_locator(), NullLocator):
                    continue
                if group not in shares:
                    shares[group] = m.draw("shift")
                    axis.set_major_locator(ShiftedLocator(axis.get_major_locator(), shares[group]))
                    tick_precision(axis, scene.spec.numbers)
    scene.on_axes_ready(shift)


MUTATOR = Mutator(number=47, _stream_id=70, key="tick-start", stage="draw", title="Start of the ticks",
                  apply=apply, order=LAST,
                  params={"shift": Choice((0.25, 0.5, 0.75))})
