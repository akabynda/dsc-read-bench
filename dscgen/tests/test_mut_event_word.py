"""Item 113, event-word."""
import io

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image

from dscgen import ConfigError, load, make_plot
from dscgen.draw import event_plot_points
from dscgen.labels import covered_points

from .helpers import ink, with_test_mutators

MUT = "event-word"
EVENTS = ["melting", "crystallization", "glass_transition"]


def cfg_with(cfg=None, more=(), **values):
    cfg = load() if cfg is None else cfg
    return (cfg.only([MUT, "event-number", *more]).set("event-number", count=[1, 4])
            .set("base", event=EVENTS).set(MUT, **values))


def renderer_of(artist):
    """A renderer for an artist of a closed figure (pyplot leaves it a canvas that cannot draw)."""
    fig = artist.figure
    if not hasattr(fig.canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    return fig.canvas.get_renderer()


def words_by_event(s):
    return {s.texts.owner(t): t for t in s.texts.artists("event texts")}


def test_the_word_of_each_type_spelled_once_for_the_plot():
    cfg = cfg_with(events=["all"])
    spellings = set()
    for seed in range(12):
        s = make_plot(cfg, seed)
        v = s.runs[MUT].values
        words = {"melting": v["melting"][0], "crystallization": v["crystallization"][0],
                 "glass_transition": v["step"][0]}
        texts = words_by_event(s)
        for c in s.curves:
            assert c.direction == "heating"
            for ev in c.drawn_events:
                assert texts[(c.index, ev.index)].get_text() == words[ev.kind]
        spellings.add(tuple(words.values()))
    assert len(spellings) >= 4


def test_a_peak_on_cooling_takes_the_crystallization_word():
    """A melting peak on a curve recorded on cooling (test-direction) is written as a crystallization."""
    with with_test_mutators() as cfg:
        cfg = cfg_with(cfg, ["test-direction"], events=["all"]).set("base", event=["melting", "glass_transition"])
        kinds = set()
        for seed in range(6):
            s = make_plot(cfg, seed)
            v = s.runs[MUT].values
            for (i, j), t in words_by_event(s).items():
                ev = s.curves[i].events[j]
                assert s.curves[i].direction == "cooling"
                assert t.get_text() == (v["step"][0] if ev.is_step else v["crystallization"][0])
                kinds.add(ev.kind)
        assert kinds == {"melting", "glass_transition"}


def test_one_event_per_curve_and_the_rotation():
    cfg = cfg_with(more=["curve-count"], events=["one per curve"], rotation=["vertical"])
    cfg = cfg.set("curve-count", count=[2, 3])
    for seed in range(4):
        s = make_plot(cfg, seed)
        owners = [s.texts.owner(t) for t in s.texts.artists("event texts")]
        assert sorted(i for i, _ in owners) == list(range(len(s.curves)))
        assert all(s.curves[i].events[j].drawn for i, j in owners)
        assert {t.get_rotation() for t in s.texts.artists("event texts")} == {90}


@pytest.mark.parametrize("flip", [None, "test-printed", "test-invert-x"])
def test_words_stand_on_the_side_the_event_faces(flip):
    with with_test_mutators() as cfg:
        cfg = cfg_with(cfg, [flip] if flip else [], events=["all"]).set("test-printed", how=["sign"])
        cfg = cfg.set("base", noise="low")
        steps = 0
        for seed in range(5):
            s = make_plot(cfg, seed)
            for (i, j), t in words_by_event(s).items():
                c, ev = s.curves[i], s.curves[i].events[j]
                ax, r = t.axes, renderer_of(t)
                to_screen = ax.transData.transform
                box, points = t.get_window_extent(r), event_plot_points(s, c, ev)
                x, y = to_screen(t.xy)
                if ev.is_step:
                    after = np.array([ev.truth["tg_C"] + 3 * ev.p["width_K"]])
                    a = s.units.x(after[0])
                    falls = to_screen((a, c.y_map(c.baseline_at(after) + ev.profile(after))[0]))[1] < \
                        to_screen((a, c.y_map(c.baseline_at(after))[0]))[1]
                    right = to_screen((a, 0))[0] > x
                    assert (box.y0 >= y - 1e-6) if falls else (box.y1 <= y + 1e-6), (flip, seed)
                    assert (box.x0 >= x - 1e-6) if right else (box.x1 <= x + 1e-6), (flip, seed)
                    steps += 1
                else:
                    up = to_screen(points["peak"])[1] > to_screen(points["onset"])[1]
                    assert (box.y0 >= y - 1e-6) if up else (box.y1 <= y + 1e-6), (flip, seed)
        assert steps


def points_on_ink(s):
    """Peak and Tg pixels that no text covers lie on the drawn line (low noise); returns how many were checked."""
    a = ink(Image.open(io.BytesIO(s.output)))
    covered, n = covered_points(s), 0
    for name, (x, y) in zip(s.points["names"], s.image.xy):
        if name[0] in ("peak", "tg") and not covered[name]:
            c, r = int(np.floor(x)), int(np.floor(y))
            assert a[max(r - 2, 0):r + 3, max(c - 2, 0):c + 3].max() > 0.5, (s.seed, name)
            n += 1
    return n


def test_points_on_ink():
    cfg = cfg_with(events=["all"]).set("base", noise="low")
    assert sum(points_on_ink(make_plot(cfg, seed)) for seed in range(6)) >= 10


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
    for name, bad in (("melting", ["Tmelt"]), ("crystallization", ["Tcc"]), ("step", ["Tg onset"]),
                      ("events", []), ("rotation", ["slanted"])):
        with pytest.raises(ConfigError):
            load().set(MUT, **{name: bad})
