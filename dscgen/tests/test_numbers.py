"""Numbers in one place: the tick chains of the main axes and scene.number."""
import pytest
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
        for text, y in s.info["y"]:  # the numbers are the data's, with a decimal comma
            if text:
                assert float(text.replace("−", "-").replace(",", ".")) == round(y, 6)
        assert s.info["number"] == "−2,35"


def in_box(scene):
    """Pixel points as shares of the main axes box, from its top-left corner: the drawing, whatever the layout."""
    xy, names = scene.image.xy, scene.points["names"]
    tl, br = xy[names.index(("box_tl",))], xy[names.index(("box_br",))]
    return (xy - tl) / (br - tl)


def test_offset_and_sign_go_through_y_map():
    """The printed numbers, the limit columns and event_y agree; the drawing and its pixel points stay."""
    import numpy as np
    from dscgen import MUTATORS
    from dscgen.labels import columns, rows
    with with_test_mutators() as cfg:
        cfg = cfg.only(["test-printed"]).set("base", event=["melting", "crystallization"])
        for seed in range(3):
            base = make_plot(cfg.only([]), seed)
            (b,) = rows(base, "x.png", columns(MUTATORS))
            for how, f in (("offset", lambda v: v + 100), ("sign", lambda v: -v)):
                s = make_plot(cfg.set("test-printed", how=how), seed)
                (r,) = rows(s, "x.png", columns(MUTATORS))
                assert r["ylim0"] == pytest.approx(f(b["ylim0"])) and r["ylim1"] == pytest.approx(f(b["ylim1"]))
                assert r["event_y"] == pytest.approx(f(b["event_y"]))
                assert np.allclose(in_box(s), in_box(base), atol=1e-6), how  # the same drawing in its box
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
