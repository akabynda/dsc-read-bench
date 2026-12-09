"""The title from fields and its line breaks, right answers on cooling, and the direction marks."""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

from dscgen import make_plot
from dscgen._bench import generator
from dscgen.draw import Title, wrap_title
from dscgen.marks import mark_direction
from dscgen.scene import Event
from dscgen.stages import truth_of

from .helpers import with_test_mutators

matplotlib.use("Agg")


def test_title_fields():
    assert Title([5.2], [10.0], ["heating"]).text() == "Sample mass 5.2 mg, heating rate 10 K/min"
    assert Title([5.2, 7.1], [10.0, 10.0], ["heating", "heating"]).text() == \
        "Sample mass 5.2, 7.1 mg, heating rate 10 K/min"
    assert Title([5.2, 7.1], [5.0, 20.0], ["cooling", "heating"]).text() == \
        "Sample mass 5.2, 7.1 mg, heating/cooling rate 5, 20 K/min"
    assert Title([5.2], [10.0], ["cooling"], override="DSC").text() == "DSC"
    assert wrap_title("a, bb, ccc, dd", len, 7) == "a, bb,\nccc, dd"
    assert wrap_title("a, bb, ccc, dd", len, 5) == "a, bb,\nccc,\ndd"


def test_title_numbers_in_the_number_style():
    from dscgen.numbers import NumberStyle
    comma = NumberStyle(decimal_comma=True)
    title = Title([5.2, 7.15], [2.5, 20.0], ["heating", "heating"])
    assert title.text(NumberStyle()) == title.text() == "Sample mass 5.2, 7.15 mg, heating rate 2.5, 20 K/min"
    assert title.text(comma) == "Sample mass 5,2; 7,15 mg, heating rate 2,5; 20 K/min"
    assert Title([12.0], [10.0], ["cooling"]).text(comma) == "Sample mass 12,0 mg, cooling rate 10 K/min"
    assert wrap_title("m 5,2; 7,15; 9,1 mg, r 10", len, 10) == "m 5,2;\n7,15;\n9,1 mg,\nr 10"
    with with_test_mutators() as cfg:  # on the plot: through spec.numbers
        cfg = cfg.only(["test-curves", "test-numbers"]).set("test-curves", k=[3, 3])
        for seed in range(3):
            s = make_plot(cfg, seed)
            assert s.title_text.replace("\n", " ") == s.spec.title.text(s.spec.numbers)
            masses = "; ".join(f"{c.mass_mg}".replace(".", ",") for c in s.curves)
            assert s.title_text.replace("\n", " ").startswith(f"Sample mass {masses} mg")


def test_the_title_stays_inside_the_figure_with_15_curves():
    with with_test_mutators() as cfg:
        cfg = cfg.only(["test-curves", "test-title-box"]).set("test-curves", k=[15, 15])
        for style in ("plain", "printout", "report"):
            for seed in range(3):
                s = make_plot(cfg.set("base", style=style), seed)
                x0, y0, x1, y1 = s.info["title_box"]
                assert 0 <= x0 < x1 <= 1 and y1 <= 1, (style, seed, s.info["title_box"])
                assert s.title_text.endswith("K/min") and "\n" in s.title_text


def test_one_curve_title_is_not_wrapped():
    with with_test_mutators() as cfg:
        s = make_plot(cfg, 1)
    assert s.title_text == f"Sample mass {s.mass_mg} mg, heating rate 10 K/min"


def event(kind, center=150.0, width=8.0, skew=0.0, height=1.0):
    return Event({"event": kind, "event_C": center, "width_K": width, "skew": skew, "height": height})


def test_truth_on_cooling():
    fine = np.linspace(100, 200, 10001)
    gauss = event("melting")
    heat, cool = truth_of(gauss, fine, 10.0), truth_of(gauss, fine, 10.0, "cooling")
    assert cool["peak_C"] == pytest.approx(heat["peak_C"], abs=0.011)
    assert cool["onset_C"] == pytest.approx(2 * heat["peak_C"] - heat["onset_C"], abs=0.02)  # the hot edge
    assert cool["dH"] == pytest.approx(heat["dH"], rel=1e-9)
    skewed = event("crystallization", skew=1.0)
    heat, cool = truth_of(skewed, fine, 10.0), truth_of(skewed, fine, 10.0, "cooling")
    assert heat["onset_C"] < heat["peak_C"] < cool["onset_C"]
    assert heat["peak_C"] - heat["onset_C"] < cool["onset_C"] - cool["peak_C"]  # the tail is on the hot side
    step = event("glass_transition", width=6.0, skew=None)
    assert truth_of(step, fine, 10.0, "cooling")["tg_C"] == pytest.approx(truth_of(step, fine, 10.0)["tg_C"],
                                                                         abs=0.01)
    with pytest.raises(ValueError):
        truth_of(gauss, fine, 10.0, "sideways")


def test_truth_follows_the_curve_direction():
    with with_test_mutators() as cfg:
        cfg = cfg.set("base", event=["melting", "crystallization"])
        for seed in range(3):
            s = make_plot(cfg.only(["test-direction"]), seed)
            c = s.curves[-1]
            ev = c.events[0]
            assert c.direction == "cooling" and ev.truth == truth_of(ev, c.fine, 10.0, "cooling")


def test_direction_marks():
    fig, ax = plt.subplots()
    try:
        x, y = np.linspace(100, 200, 101), np.linspace(0, 1, 101)
        word = mark_direction(ax, x, y, "heating")
        assert word.get_text() == "heating" and word.get_position() == (100.0, 0.0) and word.get_ha() == "left"
        word = mark_direction(ax, x, y, "cooling", word="Cooling")
        assert word.get_text() == "Cooling" and word.get_position() == (200.0, 1.0) and word.get_ha() == "right"
        arrow = mark_direction(ax, x, y, "cooling", kind="arrow", at=0.5)
        assert arrow.xy[0] < arrow.xyann[0]  # head to the left
        arrow = mark_direction(ax, x, y, "heating", kind="arrow", at=0.5)
        assert arrow.xy[0] > arrow.xyann[0]
        y[0] = np.nan
        assert mark_direction(ax, x, y, "heating").get_position()[1] == pytest.approx(0.01)  # nearest finite y
        with pytest.raises(ValueError):
            mark_direction(ax, x, y, "heating", kind="star")
    finally:
        plt.close(fig)
