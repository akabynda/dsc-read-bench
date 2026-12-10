"""Printed tick positions and a shift applied once to a shared axis."""
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MultipleLocator, ScalarFormatter

from dscgen.mutators.tick_start import apply
from dscgen.numbers import NumberStyle, TickChain, TickFormatter, tick_precision


@pytest.mark.parametrize("start,step", [(0, 2.5), (-20, 0.1), (1000000, 0.01), (0, 1e-8)])
@pytest.mark.parametrize("comma", [False, True])
def test_shifted_numbers_reconstruct_the_tick_positions(start, step, comma):
    ax = Figure().subplots()
    values = start + (np.arange(5) + 0.25) * step
    ax.set_xlim(values[0] - step, values[-1] + step)
    formatter = TickFormatter(TickChain(), NumberStyle(decimal_comma=comma), precision=10)
    ax.xaxis.set_major_formatter(formatter)
    texts = formatter.format_ticks(values)
    displayed = np.array([float(t.replace("−", "-").replace(",", ".")) for t in texts])
    reconstructed = displayed * 10. ** formatter._orderOfMagnitude + formatter.offset
    tolerance = max(step * 1e-9, 4 * np.spacing(max(abs(values))))
    np.testing.assert_allclose(reconstructed, values, rtol=0, atol=tolerance)


def test_precision_does_not_zero_small_values_when_scientific_notation_is_disabled():
    ax = Figure().subplots()
    ax.set_xlim(0, 1e-8)
    old = ScalarFormatter(useOffset=False)
    old.set_scientific(False)
    ax.xaxis.set_major_formatter(old)
    tick_precision(ax.xaxis, NumberStyle())
    values = np.array([1.25e-9, 3.75e-9, 6.25e-9, 8.75e-9])
    texts = ax.xaxis.get_major_formatter().format_ticks(values)
    np.testing.assert_allclose([float(t) for t in texts], values, rtol=0, atol=1e-18)


def test_precision_keeps_custom_formatters():
    ax = Figure().subplots()
    custom = FuncFormatter(lambda value, pos: f"{value:g} h")
    ax.xaxis.set_major_formatter(custom)
    tick_precision(ax.xaxis, NumberStyle())
    assert ax.xaxis.get_major_formatter() is custom


def test_shared_axis_is_shifted_once_and_the_record_matches():
    fig = Figure()
    ax = fig.subplots()
    right = ax.twinx()
    ax.set_xlim(0, 200)
    ax.xaxis.set_major_locator(MultipleLocator(50))
    hooks, draws = {}, []

    def draw(name):
        draws.append(name)
        return 0.25

    scene = SimpleNamespace(on_axes_ready=lambda callback: hooks.update({"draw_labels": callback}),
                            axes={"main": ax, "right": right},
                            spec=SimpleNamespace(numbers=NumberStyle()))
    apply(scene, SimpleNamespace(draw=draw))
    hooks["draw_labels"](scene, fig, {"main": ax, "right": right})
    ticks = [v for v in ax.get_xticks() if 0 <= v <= 200]
    assert ticks == [12.5, 62.5, 112.5, 162.5]
    assert draws == ["shift", "shift", "shift"]
    assert ax.xaxis.get_major_locator() is right.xaxis.get_major_locator()
    assert ax.xaxis.get_major_formatter().format_ticks(ticks) == ["12.5", "62.5", "112.5", "162.5"]
