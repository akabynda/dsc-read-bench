"""Item 114, event-letter."""
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from dscgen import ConfigError, load, make_plot
from dscgen.draw import event_plot_points

MUT = "event-letter"
ROMAN = "I II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI XVII XVIII XIX XX".split()
SIGNS = {"capital letters": list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), "small letters": list("abcdefghijklmnopqrstuvwxyz"),
         "numbers": [str(k) for k in range(1, 21)], "roman numbers": ROMAN,
         "greek letters": list("αβγδεζηθικλμνξοπρστυφχψω")}  # each kind in its order


def cfg_with(**values):
    return (load().only([MUT, "event-number", "curve-count"]).set("event-number", count=[1, 8])
            .set("curve-count", count=[1, 3]).set(MUT, **values))


def renderer_of(artist):
    """A renderer for an artist of a closed figure (pyplot leaves it a canvas that cannot draw)."""
    fig = artist.figure
    if not hasattr(fig.canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    return fig.canvas.get_renderer()


def test_every_event_takes_a_different_sign_of_the_kind():
    kinds, in_order, shuffled = set(), 0, 0
    for seed in range(12):
        s = make_plot(cfg_with(), seed)
        kind = s.runs[MUT].values["kind"][0]
        kinds.add(kind)
        texts = {s.texts.owner(t): t.get_text() for t in s.texts.artists("event texts")}
        assert len(texts) == len(s.texts.artists("event texts"))
        for c in s.curves:
            signs = [texts[(c.index, ev.index)] for ev in c.drawn_events]
            assert len(signs) == len(c.drawn_events) == len(set(signs)) and set(signs) <= set(SIGNS[kind])
            if len(signs) > 2:
                ordered = signs == sorted(signs, key=SIGNS[kind].index)
                in_order, shuffled = in_order + ordered, shuffled + (not ordered)
            for ev, sign in zip(c.drawn_events, signs):
                assert ev.info[MUT]["text"] == [sign]
    assert kinds == set(SIGNS) and shuffled > in_order  # drawn at random, not in order


def test_signs_beside_the_tops():
    for seed in range(4):
        s = make_plot(cfg_with(kind=["roman numbers"]).set("base", event=["melting", "crystallization"]), seed)
        for t in s.texts.artists("event texts"):
            i, j = s.texts.owner(t)
            c, ev = s.curves[i], s.curves[i].events[j]
            points = event_plot_points(s, c, ev)
            to_screen, box = t.axes.transData.transform, t.get_window_extent(renderer_of(t))
            top, onset = to_screen(points["peak"]), to_screen(points["onset"])
            assert t.xy == points["peak"] and box.x0 < top[0] < box.x1
            assert (box.y0 >= top[1] - 1e-6) if top[1] > onset[1] else (box.y1 <= top[1] + 1e-6)


def test_warns_with_three_or_more_of_items_111_to_115():
    marks = ["event-temperature", "event-heat", "event-word", "event-letter", "event-arrow"]
    others = [k for k in marks if k != MUT]
    for n in (3, 5):
        text = load().only([MUT, *others[:n - 1]]).check()
        assert f"WARNING: {n} of items 111-115 on together" in text
        assert "21 of 60 plots skipped with up to 15 curves, 7 of 40 with one curve; each alone: 0 of 40" in text
    for keys in ([MUT], [MUT, others[0]]):
        assert "of items 111-115 on together" not in load().only(keys).check()
    assert "WARNING" not in load().only(others[:2]).check()  # two of the five, this one off


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        load().set(MUT, kind=["hebrew letters"])
    with pytest.raises(ConfigError):
        load().set(MUT, kind=[])
