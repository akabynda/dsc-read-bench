"""Numbers on the plot, formatted in one place: the tick numbers of each axis and the numbers mutators write in texts.

spec.numbers holds the style of every number (decimal comma, minus sign). spec.ticks["x"] and spec.ticks["y"] hold a
chain of text steps for the tick numbers of the main axes, which change a number's text once it is formatted (a unit
after the last number). The numbers themselves are those of the drawn data: an offset or a sign change of the printed
numbers goes through the curves' y_map, so the axis limits and every label in plot units follow. With an empty chain
and no decimal comma matplotlib's own formatter is left in place, so the base plot keeps its bytes; otherwise
TickFormatter, matplotlib's ScalarFormatter with the chain, formats the numbers (and its offset text, "1e3").
"""
from dataclasses import dataclass, field

import numpy as np
from matplotlib.ticker import ScalarFormatter

MINUS = "−"  # the minus matplotlib prints in tick numbers


@dataclass
class NumberStyle:
    decimal_comma: bool = False   # "1,5" instead of "1.5", in tick numbers and in texts written with scene.number
    minus: str = MINUS

    def text(self, value, decimals):
        """value with `decimals` digits after the point, in this style; a value that rounds to zero has no sign."""
        return self.format(value, f".{decimals}f")

    def format(self, value, spec=""):
        """value written with a Python format spec ("" as str() writes it, "g", ".2f"), in this style; a value that
        rounds to zero has no sign."""
        text = format(abs(value), spec)
        if float(text) != 0 and value < 0:
            text = self.minus + text
        return text.replace(".", ",") if self.decimal_comma else text

    @property
    def list_separator(self):
        """Between the numbers of a list: ", ", or "; " with a decimal comma."""
        return "; " if self.decimal_comma else ", "


@dataclass
class TickChain:
    """texts: f(text, value, last) -> text, applied in order to each formatted tick number, where last tells the
    highest number inside the axis's limits."""
    texts: list = field(default_factory=list)

    def __bool__(self):
        return bool(self.texts)


def unit_after_last(unit, separator=" "):
    """A text step: the unit after the highest number inside the axis's limits."""
    return lambda text, value, last: f"{text}{separator}{unit}" if last else text


class TickFormatter(ScalarFormatter):
    """matplotlib's ScalarFormatter, through a TickChain and a NumberStyle."""

    def __init__(self, chain, style, precision=None):
        super().__init__()
        self.chain, self.style = chain, style
        # Optional decimal accuracy relative to the tick step, after scaling and offset.
        self.precision = precision

    def _set_format(self):
        super()._set_format()
        if self.precision is None or not len(self._locs):
            return
        values = (np.asarray(self._locs) - self.offset) / 10. ** self._orderOfMagnitude
        gaps = np.diff(np.unique(values))
        step = float(gaps.min()) if gaps.size else 1.0
        tolerance = max(step * 10. ** -self.precision,
                        4 * np.finfo(float).eps * max(1.0, float(np.abs(values).max())))
        decimals = next((p for p in range(16)
                         if np.max(np.abs(values - np.round(values, p))) <= tolerance), 15)
        self._format = f"%1.{decimals}f"
        if self._usetex or self._useMathText:
            self._format = r"$\mathdefault{%s}$" % self._format

    def _comma(self, text):
        return text.replace(".", ",") if self.style.decimal_comma else text

    def __call__(self, x, pos=None):
        if self.precision is not None and len(self._locs):
            value = (x - self.offset) / 10. ** self._orderOfMagnitude
            return self._comma(self._format_maybe_minus_and_locale(self._format, value))
        return self._comma(super().__call__(x, pos))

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


def tick_precision(axis, style, precision=10):
    """Keep scalar tick locations accurate through text wrappers, preserving custom formatters.

    precision is the number of decimal digits of the tick step retained in the printed numbers.
    The formatter still chooses only as many decimal places as those locations need.
    """
    formatter = axis.get_major_formatter()
    parent = None
    while hasattr(formatter, "inner"):
        parent, formatter = formatter, formatter.inner
    if isinstance(formatter, TickFormatter):
        formatter.precision = precision
    elif type(formatter) is ScalarFormatter:
        new = TickFormatter(TickChain(), style, precision=precision)
        new.set_useOffset(formatter.get_useOffset() or formatter.offset)
        new.set_scientific(formatter._scientific)
        new.set_powerlimits(formatter._powerlimits)
        new.set_useMathText(formatter.get_useMathText())
        new.set_useLocale(formatter.get_useLocale())
        if parent is None:
            axis.set_major_formatter(new)
        else:
            new.set_axis(axis)
            parent.inner = new


def install(ax, chains, style):
    """Put TickFormatter on each axis of ax whose chain has steps, or on both when the style has a decimal comma."""
    for name, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
        chain = chains.get(name, TickChain())
        if chain or style.decimal_comma:
            axis.set_major_formatter(TickFormatter(chain, style))
