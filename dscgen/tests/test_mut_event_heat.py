"""Item 112, event-heat."""
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from dscgen import ConfigError, load, make_plot
from dscgen.draw import event_plot_points

from .helpers import with_test_mutators

MUT = "event-heat"
EVENTS = ["melting", "crystallization", "glass_transition"]


def cfg_with(cfg=None, more=(), **values):
    cfg = load() if cfg is None else cfg
    return (cfg.only([MUT, "event-number", *more]).set("event-number", count=[1, 3])
            .set("base", event=EVENTS).set(MUT, **values))


def renderer_of(artist):
    """A renderer for an artist of a closed figure (pyplot leaves it a canvas that cannot draw)."""
    fig = artist.figure
    if not hasattr(fig.canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    return fig.canvas.get_renderer()


def test_the_true_heat_of_every_peak():
    cfg = cfg_with(events=["all"], decimals=[0, 2])
    steps = 0
    for seed in range(10):
        s = make_plot(cfg, seed)
        d = s.runs[MUT].values["decimals"][0]
        owners = [s.texts.owner(t) for t in s.texts.artists("event texts")]
        texts = dict(zip(owners, s.texts.artists("event texts")))
        assert len(texts) == len(owners)
        for c in s.curves:
            for ev in c.drawn_events:
                if ev.is_step:
                    assert (c.index, ev.index) not in texts
                    steps += 1
                    continue
                assert texts[(c.index, ev.index)].get_text() == f"{ev.truth['dH']:.{d}f} J/g"
    assert steps


def test_a_decimal_comma_and_one_peak_per_curve():
    with with_test_mutators() as cfg:
        cfg = cfg_with(cfg, ["test-numbers", "curve-count"], events=["one per curve"], decimals=[1, 1])
        cfg = cfg.set("curve-count", count=[2, 3]).set("base", event=["melting", "crystallization"])
        for seed in range(4):
            s = make_plot(cfg, seed)
            texts = s.texts.artists("event texts")
            assert sorted(s.texts.owner(t)[0] for t in texts) == list(range(len(s.curves)))
            for t in texts:
                i, j = s.texts.owner(t)
                dH = s.curves[i].events[j].truth["dH"]
                assert t.get_text() == f"{dH:.1f} J/g".replace(".", ",")


@pytest.mark.parametrize("flip", [None, "test-printed"])
def test_texts_beyond_the_top_on_the_screen(flip):
    with with_test_mutators() as cfg:
        cfg = cfg_with(cfg, [flip] if flip else [], events=["all"], rotation=["horizontal", "vertical"])
        cfg = cfg.set("test-printed", how=["sign"]).set("base", event=["melting", "crystallization"])
        for seed in range(5):
            s = make_plot(cfg, seed)
            for t in s.texts.artists("event texts"):
                i, j = s.texts.owner(t)
                c, ev = s.curves[i], s.curves[i].events[j]
                ax, r = t.axes, renderer_of(t)
                points = event_plot_points(s, c, ev)
                top, onset = ax.transData.transform(points["peak"]), ax.transData.transform(points["onset"])
                box = t.get_window_extent(r)
                assert t.xy == points["peak"] and box.x0 < top[0] < box.x1
                assert (box.y0 >= top[1] - 1e-6) if top[1] > onset[1] else (box.y1 <= top[1] + 1e-6), (flip, seed)
                frame = ax.get_window_extent(r)
                assert frame.y0 <= box.y0 and box.y1 <= frame.y1  # room was made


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
    for name, bad in (("decimals", [-1, 1]), ("events", ["each"]), ("rotation", [90])):
        with pytest.raises(ConfigError):
            load().set(MUT, **{name: bad})
