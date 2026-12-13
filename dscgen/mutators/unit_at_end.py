"""Item 40, unit-at-end: the horizontal axis has no label; its unit follows the last number of its row. The core's tick
chain writes it (numbers.unit_after_last) on the main axes. Every other axes whose x axis is temperature (it shares the
main x axis or draws curves) loses its own x label too and gets the unit the same way; an axes about something else,
such as an inset of another quantity, keeps both. A draw hook that runs last in the stage reaches axes other mutators
add: a core TickFormatter gets the chain, any other formatter is wrapped, so a custom formatter another mutator set
stays (an axes that shares its x axis with the main one shares the formatter too)."""
from matplotlib.ticker import Formatter

from ..mutator import Mutator
from ..numbers import TickFormatter, unit_after_last

LAST = 10_000  # order within the draw stage: after the mutators that add axes


class UnitAfterLast(Formatter):
    """A formatter another mutator set, with the chain applied to its texts as TickFormatter applies it."""

    def __init__(self, inner, chain):
        super().__init__()
        self.inner, self.chain = inner, chain

    def set_axis(self, axis):
        super().set_axis(axis)
        self.inner.set_axis(axis)

    def set_locs(self, locs):
        self.inner.set_locs(locs)

    def __call__(self, x, pos=None):
        return self.inner(x, pos)

    def format_ticks(self, values):
        texts = self.inner.format_ticks(values)
        lo, hi = sorted(self.axis.get_view_interval())
        inside = [v for v in values if lo - 1e-9 * abs(hi - lo) <= v <= hi + 1e-9 * abs(hi - lo)]
        last = max(inside) if inside else None
        out = []
        for text, v in zip(texts, values):
            for step in self.chain.texts:
                text = step(text, v, v == last)
            out.append(text)
        return out

    def get_offset(self):
        return self.inner.get_offset()


def apply(scene, m):
    scene.spec.xlabel.name = None
    scene.spec.ticks["x"].texts.append(unit_after_last(scene.units.x_unit))

    def other_axes(scene, fig, axes):
        main = scene.axes["main"]
        with_curves = {line.axes for line in scene.spec.lines if line.curve is not None} | scene.temperature_axes
        for name, ax in axes.items():
            # only axes whose x axis is temperature: those that share the main x axis or draw curves
            if name == "main" or not (ax.get_shared_x_axes().joined(ax, main) or name in with_curves):
                continue
            ax.set_xlabel("")
            formatter = ax.xaxis.get_major_formatter()
            if isinstance(formatter, TickFormatter):
                formatter.chain = scene.spec.ticks["x"]
            elif not isinstance(formatter, UnitAfterLast):
                ax.xaxis.set_major_formatter(UnitAfterLast(formatter, scene.spec.ticks["x"]))
    scene.on_axes_ready(other_axes)


MUTATOR = Mutator(number=40, _stream_id=60, key="unit-at-end", stage="draw", title="Unit in the row of numbers",
                  apply=apply,
                  params={}, order=LAST)
