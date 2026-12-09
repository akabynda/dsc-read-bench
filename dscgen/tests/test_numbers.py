"""Numbers in one place: the tick chains of the main axes and scene.number."""
from matplotlib.ticker import ScalarFormatter

from dscgen import make_plot
from dscgen.numbers import NumberStyle, TickFormatter

from .helpers import with_test_mutators


def test_number_style():
    assert NumberStyle().text(2.346, 2) == "2.35" and NumberStyle().text(-1.5, 1) == "\u22121.5"
    assert NumberStyle().text(-0.001, 2) == "0.00"  # rounds to zero: no sign
    assert NumberStyle(decimal_comma=True).text(3.25, 2) == "3,25"
    assert NumberStyle(minus="-").text(-4, 0) == "-4"


def test_tick_chains_on_the_plot():
    with with_test_mutators() as cfg:
        base = make_plot(cfg, 3)
        assert not base.spec.ticks["x"] and not base.spec.numbers.decimal_comma
        s = make_plot(cfg.only(["test-numbers"]), 3)
        lo, hi = s.info["x_view"]
        visible = [(t, x) for t, x in s.info["x"] if lo <= x <= hi and t]
        assert visible[-1][0].endswith(" K") and not any(t.endswith("K") for t, _ in visible[:-1])
        for text, y in s.info["y"]:
            if text:
                assert float(text.replace("\u2212", "-").replace(",", ".")) == round(y + 100, 6)
        assert any("," in t for t, _ in s.info["y"] + s.info["x"]) or all(
            float(t.replace(",", ".").replace(" K", "").replace("\u2212", "-")).is_integer() for t, _ in visible)
        assert s.info["number"] == "\u22122,35"


def test_default_formatter_is_matplotlibs():
    import matplotlib.pyplot as plt
    from dscgen import numbers
    fig, ax = plt.subplots()
    try:
        numbers.install(ax, {"x": numbers.TickChain(), "y": numbers.TickChain()}, NumberStyle())
        assert type(ax.yaxis.get_major_formatter()) is ScalarFormatter
        numbers.install(ax, {"x": numbers.TickChain(), "y": numbers.TickChain()}, NumberStyle(decimal_comma=True))
        assert isinstance(ax.yaxis.get_major_formatter(), TickFormatter)
    finally:
        plt.close(fig)
