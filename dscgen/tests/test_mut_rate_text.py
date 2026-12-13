"""Item 87, rate-text."""
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from dscgen import ConfigError, PlotFailed, load, make_plot
from dscgen.marks import start_index

from .helpers import with_test_mutators

MUT = "rate-text"
FORMS = ("K/min", "°C/min", "°C min⁻¹")


def renderer_of(artist):
    """A renderer for an artist of a closed figure (pyplot leaves it a canvas that cannot draw)."""
    fig = artist.figure
    if not hasattr(fig.canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    return fig.canvas.get_renderer()


def test_once_in_a_corner():
    with with_test_mutators() as cfg:
        cfg = cfg.only([MUT, "test-curves"]).set("test-curves", k=[1, 3]).set(MUT, place=["once in a corner"])
        forms = set()
        for seed in range(9):
            s = make_plot(cfg, seed)
            (t,) = s.texts.artists("corner texts")
            form = s.runs[MUT].values["form"][0]
            assert t.get_text() == f"10 {form}" and not s.texts.artists("other")
            assert s.texts.owner(t) == ((0, None) if len(s.curves) == 1 else (None, None))
            assert s.runs[MUT].values["corner"][0] != s.layout.get("corner")
            forms.add(form)
        assert forms == set(FORMS)
        s = make_plot(cfg.only([MUT, "test-curves", "test-rates"]).set("test-curves", k=[3, 3]), 0)
        assert s.texts.artists("corner texts")[0].get_text() == f"5, 10, 15 {s.runs[MUT].values['form'][0]}"


def test_at_the_start_of_each_curve():
    with with_test_mutators() as cfg:
        cfg = cfg.only([MUT, "test-curves", "test-rates", "test-direction"]).set("test-curves", k=[2, 3])
        cfg = cfg.set(MUT, place=["at each curve"], form=["K/min"])
        for seed in range(4):
            s = make_plot(cfg, seed)
            texts = s.texts.artists("other")
            assert len(texts) == len(s.curves) and not s.texts.artists("corner texts")
            assert s.curves[-1].direction == "cooling"
            for c, t in zip(s.curves, texts):
                i = start_index(c.x, c.direction)
                assert t.get_text() == f"{c.rate_K_per_min:g} K/min" and s.texts.owner(t) == (c.index, None)
                assert t.xy == (c.x[i], c.y[i])
                r = renderer_of(t)
                box, frame = t.get_window_extent(r), t.axes.get_window_extent(r)
                assert frame.x0 <= box.x0 and box.x1 <= frame.x1  # inward from the start
                x = t.axes.transData.transform(t.xy)[0]
                assert (abs(box.x0 - x) < 1e-6) if c.direction == "heating" else (abs(box.x1 - x) < 1e-6)


@pytest.mark.parametrize("count, vary", [(12, False), (12, True), (18, False)])
def test_rates_on_thin_strips_keep_their_own_starts(count, vary):
    keys = ["curve-count", "strips", MUT] + (["scan-rate"] if vary else [])
    cfg = load().only(keys).set("curve-count", count=count).set("strips", scales="one scale")
    scene = make_plot(cfg.set(MUT, place="at each curve", form="K/min"), 0)
    fig = scene.curves[0].handle.figure
    FigureCanvasAgg(fig)
    assert len(scene.curves) == count
    for dpi in (100, scene.spec.dpi):
        fig.set_dpi(dpi)
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        for c in scene.curves:
            rate, = scene.texts.artists("other", curve=c)
            assert rate.get_text() == f"{c.rate_K_per_min:g} K/min" and rate.axes is c.handle.axes
            i = start_index(c.x, c.direction)
            assert rate.xy == (c.x[i], c.y[i])
            box, frame = rate.get_window_extent(r), rate.axes.bbox
            assert frame.contains(*box.p0) and frame.contains(*box.p1)
            x, y = rate.axes.transData.transform(rate.xy)
            assert not box.contains(x, y)
            assert max(abs(v) for v in rate.xyann) <= 4.0


def test_rate_too_tall_for_its_strip_fails_explicitly():
    cfg = load().only(["curve-count", "strips", MUT]).set("curve-count", count=32)
    cfg = cfg.set("strips", scales="one scale").set(MUT, place="at each curve", form="K/min")
    with pytest.raises(PlotFailed, match=r"panel 0: rate '10 K/min' cannot fit near its start in strip [0-9]+"):
        make_plot(cfg, 0)


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        load().set(MUT, place=["in the title"])
    with pytest.raises(ConfigError, match="not among the options"):
        load().set(MUT, form=["K/s"])
