"""Item 116, direction-arrow."""
import numpy as np
import pytest

from dscgen import MUTATORS, ConfigError, PlotFailed, load, make_plot
from dscgen.marks import start_index

from .helpers import with_test_mutators

MUT = "direction-arrow"
WORDS = {"heating": {"heating", "Heating", "2nd heating"}, "cooling": {"cooling", "Cooling"}}


def loops(cfg, kind, more=()):
    """Curves with a cooling branch each (test-branch), marked as `kind` says."""
    return (cfg.only([MUT, "test-branch", "curve-count", *more]).set("curve-count", count=[1, 3])
            .set(MUT, kind=[kind]))


def lines_of(s):
    return [line for c in s.curves for line in c.lines]


def arrows(s):
    """Annotations without text that have an arrow, in the order drawn."""
    ax = s.curves[0].handle.axes
    return [a for a in ax.texts if not a.get_text() and getattr(a, "arrow_patch", None) is not None]


def test_a_word_at_the_start_of_every_curve_and_branch():
    with with_test_mutators() as cfg:
        made = 0
        for seed in range(10):
            try:
                s = make_plot(loops(cfg, "word"), seed)
            except PlotFailed as error:
                assert "a direction word cannot fit near its line's start" in str(error)
                continue
            made += 1
            lines, words = lines_of(s), s.texts.artists("other")
            assert len(lines) == len(words) == 2 * len(s.curves) and not arrows(s)
            v = s.runs[MUT].values
            for line, t in zip(lines, words):
                i = start_index(line.x, line.direction)
                assert t.get_text() == v[line.direction][0] and t.get_text() in WORDS[line.direction]
                assert t.xy == (line.x[i], line.y[i]) and t.get_color() == line.color
                assert s.texts.owner(t) == (line.index, None) and line.info[MUT]["word"] == [t.get_text()]
                assert t.get_ha() == ("left" if line.direction == "heating" else "right")  # it runs inward
        assert made >= 7  # three crowded branch pairs have no clear position near their starts


@pytest.mark.parametrize("kind", ["arrow beside", "head on curve", "word and arrow beside"])
def test_arrows_point_the_way_of_recording(kind):
    with with_test_mutators() as cfg:
        has_word = kind.startswith("word")
        made = 0
        for seed in range(10 if has_word else 4):
            try:
                s = make_plot(loops(cfg, kind), seed)
            except PlotFailed as error:
                assert has_word and "a direction word cannot fit near its line's start" in str(error)
                continue
            made += 1
            lines, drawn = lines_of(s), arrows(s)
            assert len(drawn) == len(lines)
            assert len(s.texts.artists("other")) == (len(lines) if kind.startswith("word") else 0)
            for line, a in zip(lines, drawn):
                (at,) = line.info[MUT]["arrow_at"]
                assert 0.05 <= at <= 0.95
                (hx, hy), (tx, ty) = a.xy, a.xyann
                assert (hx > tx) == (line.direction == "heating") and a.arrow_patch.get_edgecolor() is not None
                i = int(round(at * (len(line.x) - 1)))
                if kind == "head on curve":  # on the noise-free line, its base on the line behind the tip
                    assert (hx, hy) == (line.x[i], line.y_clean[i])
                    j = int(np.flatnonzero(line.x == tx)[0])
                    assert ty == line.y_clean[j] and abs(j - i) >= 1
                else:  # above the highest point of the line under it, the arrow's middle at the place drawn
                    assert hy == ty and (hx + tx) / 2 == pytest.approx(line.x[i])
                    under = np.abs(line.x - line.x[i]) <= abs(hx - tx) / 2 + 1e-9
                    assert hy == np.nanmax(line.y[under])
        assert made >= (7 if has_word else 4)


def test_arrows_beside_stay_above_on_an_inverted_axis():
    with with_test_mutators() as cfg:
        cfg = loops(cfg, "arrow beside", ["test-printed"]).set("test-printed", how=["sign"])
        for seed in range(3):
            s = make_plot(cfg, seed)
            for line, a in zip(lines_of(s), arrows(s)):
                hx, hy = a.xy
                under = np.abs(line.x - (hx + a.xyann[0]) / 2) <= abs(hx - a.xyann[0]) / 2 + 1e-9
                assert hy == np.nanmin(line.y[under])  # the lowest number is the highest point on the screen


@pytest.mark.skipif("cooling" not in MUTATORS, reason="item 36 is not in this repository")
def test_item_36_adds_no_words_when_this_item_marks():
    cfg = load().only([MUT, "cooling", "curve-count"]).set("cooling", scope=["per curve"]).set(MUT, kind=["word"])
    cfg = cfg.set("curve-count", count=[2, 3])
    made = 0
    for seed in range(10):
        try:
            s = make_plot(cfg, seed)
        except PlotFailed as error:
            assert "a direction word cannot fit near its line's start" in str(error)
            continue
        made += 1
        assert all("cooling" not in c.info for c in s.curves)
        assert [t.get_text() in WORDS[c.direction] for c, t in zip(s.curves, s.texts.artists("other"))] == \
            [True] * len(s.curves)
    assert made >= 9


def test_limits():
    for name, bad in (("kind", ["arrow"]), ("heating", ["first heating"]), ("cooling", ["Cooling run"])):
        with pytest.raises(ConfigError, match="not among the options"):
            load().set(MUT, **{name: bad})
