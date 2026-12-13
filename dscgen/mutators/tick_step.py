"""Item 46, tick-step: on each axis of every axes, the tick step is drawn from the round steps (1, 2, 2.5 or 5 times a
power of ten) that give between A and B ticks inside the axis limits however the ticks are shifted (floor(span / step) from A to B - 1), and the ticks are placed with matplotlib's
MultipleLocator. An axis shared with an earlier one (a twin's x) takes that axis's step. The draw runs after the limits
are final and after the mutators that add axes (order 10000). A plot with an axis for which no round step gives A to B
ticks raises PlotFailed."""
import math

from matplotlib.ticker import MultipleLocator, NullLocator

from ..mutator import Mutator
from ..params import IntRange
from ..scene import PlotFailed

LAST = 10_000  # order within the draw stage: after the mutators that add axes
ROUND = (1, 2, 2.5, 5)


def tick_count(step, lo, hi):
    """Multiples of step in [lo, hi]."""
    eps = 1e-9
    return math.floor(hi / step + eps) - math.ceil(lo / step - eps) + 1


def round_steps(lo, hi, a, b):
    """The round steps whose tick count stays in [a, b] whatever the ticks' shift (item 47): the multiples of the step in
    [lo, hi] number floor(span / step) or one more, so floor(span / step) must lie in [a, b - 1]. Ascending."""
    span = hi - lo
    k0, k1 = math.floor(math.log10(span / b)) - 1, math.ceil(math.log10(span / a)) + 1
    steps = sorted(float(f"{d}e{k}") for k in range(k0, k1 + 1) for d in ROUND)
    return [s for s in steps if a <= math.floor((hi - lo) / s + 1e-9) <= b - 1]


def axis_groups(axes, name):
    """[(axes, first axes of its group)]: axes that share their `name` axis form a group."""
    first, out = {}, []
    for ax in axes.values():
        group = next((first[r] for r in first if getattr(ax, f"get_shared_{name}_axes")().joined(ax, r)), ax)
        first[ax] = group
        out.append((ax, group))
    return out


def apply(scene, m):
    a, b = m.settings["ticks"]
    chosen = {name: {} for name in ("x", "y")}

    def place(scene, fig, axes):
        for name in ("x", "y"):
            steps = chosen[name]
            for ax, group in axis_groups(scene.axes, name):
                if ax not in axes.values():
                    continue
                axis = getattr(ax, f"{name}axis")
                if isinstance(axis.get_major_locator(), NullLocator):
                    continue
                if group not in steps:
                    lo, hi = sorted(getattr(ax, f"get_{name}lim")())
                    options = round_steps(lo, hi, a, b)
                    if not options:
                        raise PlotFailed(f"no round tick step gives {a:g} to {b:g} ticks on {name} within {lo:g}…{hi:g}")
                    steps[group] = options[int(m.rng.integers(len(options)))]
                    m.record(f"step_{name}", steps[group])
                    axis.set_major_locator(MultipleLocator(steps[group]))
    scene.on_axes_ready(place)


MUTATOR = Mutator(
    number=46, _stream_id=69, key="tick-step", stage="draw", title="Number of ticks", apply=apply, order=LAST,
    params={"ticks": IntRange(lo=2, check=lambda a, b: None if 2 * a <= b else "2A ≤ B is required", note="2A ≤ B")},
)
