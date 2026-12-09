"""Item 115, event-arrow."""
import contextlib

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from dscgen import MUTATORS, ConfigError, PlotFailed, load, make_plot
from dscgen.draw import event_plot_points
from dscgen.mutator import Mutator
from dscgen.texts import text_beside_event

from .helpers import with_test_mutators

MUT = "event-arrow"
SIDES = {"top": (0, 1), "bottom": (0, -1), "left": (-1, 0), "right": (1, 0)}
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


def arrows(s):
    """The arrows drawn on the plot's axes: annotations without text that have an arrow."""
    ax = s.curves[0].handle.axes
    return [a for a in ax.texts if not a.get_text() and getattr(a, "arrow_patch", None) is not None]


def test_arrows_end_at_the_tops_and_come_from_the_side_drawn():
    cfg = cfg_with(events=["all"], length=[0.05, 0.15])
    seen, cut = set(), 0
    for seed in range(12):
        s = make_plot(cfg, seed)
        v = s.runs[MUT].values
        side, length, kind = SIDES[v["side"][0]], v["length"][0], v["kind"][0]
        assert 0.05 <= length <= 0.15
        drawn = arrows(s)
        events = [(c, ev) for c in s.curves for ev in c.drawn_events]
        assert len(drawn) == len(events)
        for a, (c, ev) in zip(drawn, events):
            assert a.xy == event_plot_points(s, c, ev)["tg" if ev.is_step else "peak"]
            r = renderer_of(a)
            fig, frame = a.figure, a.axes.get_window_extent(r)
            head, tail = a.axes.transData.transform(a.xy), np.array(a.xyann) * fig.dpi / 72
            far = np.hypot(*tail) * 72 / fig.dpi
            height = a.axes.get_position().height * fig.get_size_inches()[1] * 72
            assert np.allclose(tail / np.hypot(*tail), side, atol=1e-9)  # straight from the side drawn
            end = head + tail
            assert frame.x0 - 1e-6 <= end[0] <= frame.x1 + 1e-6 and frame.y0 - 1e-6 <= end[1] <= frame.y1 + 1e-6
            if far < length * height - 1e-6:  # cut at the frame
                cut += 1
                assert min(abs(end[0] - frame.x0), abs(end[0] - frame.x1), abs(end[1] - frame.y0),
                           abs(end[1] - frame.y1)) < 1e-6
            else:
                assert far == pytest.approx(length * height, rel=1e-9)
            assert ev.info[MUT]["length"] == [pytest.approx(far / height, rel=1e-9)]
            style = a.arrow_patch.get_arrowstyle()
            assert type(style).__name__ == ("CurveB" if kind == "arrow" else "Curve")
            seen.add((v["side"][0], kind))
    assert len(seen) >= 5 and cut <= 2  # room is made, so an arrow is rarely cut


def test_one_event_per_curve():
    cfg = cfg_with(more=["curve-count"], events=["one per curve"]).set("curve-count", count=[2, 3])
    for seed in range(4):
        s = make_plot(cfg, seed)
        lengths = [ev.info.get(MUT) for c in s.curves for ev in c.drawn_events]
        assert sum(x is not None for x in lengths) == len(s.curves) == len(arrows(s))


def _label(scene, m):
    """A text beside every drawn event, placed before item 115's arrows."""
    def place(scene, fig, axes):
        for c in scene.curves:
            for ev in c.drawn_events:
                text_beside_event(scene, c, ev, "label")
    scene.on("draw_curves", place)


LABEL = Mutator(9301, "test-label-before-arrows", "draw", {}, _label, order=114.5)


@contextlib.contextmanager
def with_label(cfg):
    MUTATORS[LABEL.key] = LABEL
    try:
        yield cfg.update({"mutators": {LABEL.key: {"on": True, "p": 1}}})
    finally:
        MUTATORS.pop(LABEL.key)


@pytest.mark.parametrize("side", ["top", "bottom"])
def test_texts_in_the_way_stand_at_the_far_end(side):
    """Texts beside a peak on the side the arrow comes from move out beyond its far end; the others stay put."""
    cfg = cfg_with(events=["all"], side=[side]).set("base", event=["melting", "crystallization"])
    with with_label(cfg) as cfg:
        moved = kept = 0
        for seed in range(6):
            s = make_plot(cfg, seed)
            for a, t in zip(arrows(s), s.texts.artists("event texts")):
                assert t.xy == a.xy
                r = renderer_of(t)
                box, end = t.get_window_extent(r), a.axes.transData.transform(a.xy)[1] + a.xyann[1] * t.figure.dpi / 72
                if (t.get_va() == "bottom") == (side == "top"):
                    assert (box.y0 >= end - 1e-6) if side == "top" else (box.y1 <= end + 1e-6), seed
                    moved += 1
                else:
                    assert t.xyann[1] == pytest.approx(-4.0 if side == "top" else 4.0)
                    kept += 1
        assert moved and kept


def test_arrows_on_inverted_axes():
    with with_test_mutators() as cfg:
        cfg = cfg_with(cfg, ["test-printed"], side=["top"], length=[0.1, 0.1]).set("test-printed", how=["sign"])
        for seed in range(3):
            s = make_plot(cfg, seed)
            assert s.spec.limits["y"].inverted
            for a in arrows(s):
                assert a.xyann[0] == 0 and a.xyann[1] > 0  # still from above on the screen


TOGETHER = ["event-temperature", "event-heat", "event-word", "event-letter", MUT]


def test_items_111_to_115_together():
    """Every event text and arrow of a plot made lies inside the frame of its axes after the final layout; a plot
    where one does not is skipped, and only for that. Alone each item skipped none of 40 such plots; together, with up
    to 15 curves, about a third are skipped (21 of 60 measured), each with a margin at its cap, a whole data range."""
    cfg = load().only(TOGETHER + ["event-number", "curve-count"])
    made = skipped = 0
    for seed in range(20):
        try:
            s = make_plot(cfg, seed)
        except PlotFailed as e:
            assert "leaves the frame of its axes" in str(e)
            skipped += 1
            continue
        made += 1
        texts = s.texts.artists("event texts")
        r = renderer_of(texts[0])
        for a in texts + arrows(s):
            box, frame = a.get_window_extent(r), a.axes.get_window_extent(r)
            if a.get_text():
                assert frame.x0 <= box.x0 and box.x1 <= frame.x1 and frame.y0 <= box.y0 and box.y1 <= frame.y1
            else:  # an arrow: its ends
                head = a.axes.transData.transform(a.xy)
                tail = head + np.array(a.xyann) * a.figure.dpi / 72
                for x, y in (head, tail):
                    assert frame.x0 - 1e-6 <= x <= frame.x1 + 1e-6 and frame.y0 - 1e-6 <= y <= frame.y1 + 1e-6
    assert made >= 10 and skipped <= 10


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
    for name, bad in (("length", [0, 0.1]), ("length", [0.1, 1]), ("length", [0.3, 0.2]), ("side", ["above"]),
                      ("kind", ["dashed"]), ("events", ["none"])):
        with pytest.raises(ConfigError):
            load().set(MUT, **{name: bad})
