"""Item 51, decimal-sign: a comma in every number of the figure. It runs first in the layout stage (order -1), so that
numbers written with scene.number by any later mutator, at the layout stage or after, already have the comma. The
core's number style (spec.numbers) writes the title, the tick numbers and offset text of the main axes and every text
written with scene.number. A draw hook gives the other axes (inset, right axis, panels) the comma: a plain scalar
formatter is replaced by the core's TickFormatter with its settings kept, any other formatter is wrapped, so a custom
formatter another mutator set stays."""
from matplotlib.ticker import Formatter, ScalarFormatter

from ..mutator import Mutator
from ..numbers import TickChain, TickFormatter


class Commas(Formatter):
    """A formatter another mutator set, its texts and offset text with the comma."""

    def __init__(self, inner, style):
        super().__init__()
        self.inner, self.style = inner, style

    def set_axis(self, axis):
        super().set_axis(axis)
        self.inner.set_axis(axis)

    def set_locs(self, locs):
        self.inner.set_locs(locs)

    def _comma(self, text):
        return text.replace(".", ",") if self.style.decimal_comma else text

    def __call__(self, x, pos=None):
        return self._comma(self.inner(x, pos))

    def format_ticks(self, values):
        return [self._comma(t) for t in self.inner.format_ticks(values)]

    def get_offset(self):
        return self._comma(self.inner.get_offset())


def with_comma(old, style):
    """`old` with the comma: the core's TickFormatter carrying a plain ScalarFormatter's settings, else a wrapper."""
    if isinstance(old, (TickFormatter, Commas)):
        return old
    if type(old) is ScalarFormatter:
        new = TickFormatter(TickChain(), style)
        new.set_useOffset(old._useOffset)
        new.set_scientific(old._scientific)
        new.set_powerlimits(old._powerlimits)
        new.set_useMathText(old._useMathText)
        return new
    return Commas(old, style)


def apply(scene, m):
    scene.spec.numbers.decimal_comma = True

    def other_axes(scene, fig, axes):
        for name, ax in axes.items():
            if name != "main":
                for axis in (ax.xaxis, ax.yaxis):
                    axis.set_major_formatter(with_comma(axis.get_major_formatter(), scene.spec.numbers))
    scene.on("draw_labels", other_axes)


MUTATOR = Mutator(number=51, _stream_id=75, key="decimal-sign", stage="layout", title="Comma in numbers", apply=apply,
                  params={}, order=-1)
