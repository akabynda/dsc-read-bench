"""Numbers on the plot, formatted in one place: the tick numbers of each axis and the numbers mutators write in texts.

spec.numbers holds the style of every number (decimal comma, minus sign). spec.ticks["x"] and spec.ticks["y"] hold a
chain for the tick numbers of the main axes: value steps change the number before it is formatted (an offset, a sign),
text steps change its text after (a unit after the last number). With an empty chain and no decimal comma matplotlib's
own formatter is left in place, so the base plot keeps its bytes; otherwise TickFormatter, matplotlib's
ScalarFormatter with the chain, formats the numbers (and its offset text, "1e3").
"""
from dataclasses import dataclass, field

from matplotlib.ticker import ScalarFormatter

MINUS = "−"  # the minus matplotlib prints in tick numbers


@dataclass
class NumberStyle:
    decimal_comma: bool = False   # "1,5" instead of "1.5", in tick numbers and in texts written with scene.number
    minus: str = MINUS

    def text(self, value, decimals):
        """value with `decimals` digits after the point, in this style; a value that rounds to zero has no sign."""
        text = f"{abs(value):.{decimals}f}"
        if float(text) != 0 and value < 0:
            text = self.minus + text
        return text.replace(".", ",") if self.decimal_comma else text


@dataclass
class TickChain:
    """values: f(value) -> value, before formatting, in order; texts: f(text, value, last) -> text, after, in order,
    where last tells the highest number inside the axis's limits."""
    values: list = field(default_factory=list)
    texts: list = field(default_factory=list)

    def __bool__(self):
        return bool(self.values or self.texts)


def add_offset(c):
    """A value step: every number plus c."""
    return lambda v: v + c


def negate():
    """A value step: every number with the other sign (0 stays 0)."""
    return lambda v: -v + 0.0


def unit_after_last(unit, separator=" "):
    """A text step: the unit after the highest number inside the axis's limits."""
    return lambda text, value, last: f"{text}{separator}{unit}" if last else text


class TickFormatter(ScalarFormatter):
    """matplotlib's ScalarFormatter, through a TickChain and a NumberStyle."""

    def __init__(self, chain, style):
        super().__init__()
        self.chain, self.style = chain, style

    def _value(self, v):
        for step in self.chain.values:
            v = step(v)
        return v

    def _comma(self, text):
        return text.replace(".", ",") if self.style.decimal_comma else text

    def set_locs(self, locs):
        super().set_locs([self._value(v) for v in locs])

    def __call__(self, x, pos=None):
        return self._comma(super().__call__(self._value(x), pos))

    def format_ticks(self, values):
        self.set_locs(values)
        lo, hi = sorted(self.axis.get_view_interval()) if self.axis is not None else (min(values), max(values))
        inside = [v for v in values if lo - 1e-9 * abs(hi - lo) <= v <= hi + 1e-9 * abs(hi - lo)]
        last = max(inside) if inside else None
        texts = []
        for i, v in enumerate(values):
            text = self(v, i)
            for step in self.chain.texts:
                text = step(text, v, v == last)
            texts.append(text)
        return texts

    def get_offset(self):
        return self._comma(super().get_offset())


def install(ax, chains, style):
    """Put TickFormatter on each axis of ax whose chain has steps, or on both when the style has a decimal comma."""
    for name, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
        chain = chains.get(name, TickChain())
        if chain or style.decimal_comma:
            axis.set_major_formatter(TickFormatter(chain, style))
