"""Item 111, event-temperature."""
import io

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image

from dscgen import ConfigError, PlotFailed, load, make_plot
from dscgen._bench import generator
from dscgen.draw import event_plot_points
from dscgen.labels import covered_points

from .helpers import ink, with_test_mutators

MUT = "event-temperature"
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


def event_texts(s):
    """{(curve, event): text} of the plot's event texts; one text per event."""
    texts = {}
    for t in s.texts.artists("event texts"):
        assert s.texts.owner(t) not in texts
        texts[s.texts.owner(t)] = t
    return texts


def printed(line, unit):
    """The number of a printed line, and its unit (None without)."""
    number, _, rest = line.partition(" ")
    return float(number.replace(",", ".")), rest or None


def test_values_are_the_right_answers_and_the_mirrored_onset():
    cfg = cfg_with(peak=["start", "top", "end"], decimals=[2, 2], unit=["yes"], events=["all"])
    seen, subsets = set(), set()
    for seed in range(14):
        s = make_plot(cfg.set(MUT, step=[["start", "middle", "end"][seed % 3]]), seed)
        texts, offset = event_texts(s), 273.15 if s.units.x_unit == "K" else 0
        for c in s.curves:
            for ev in c.drawn_events:
                rec = ev.info[MUT]
                kinds, values = rec["temperatures"][0], rec["values_C"][0]
                lines = texts[(c.index, ev.index)].get_text().split("\n")
                assert len(lines) == len(kinds) == len(values)
                for line, value in zip(lines, values):
                    number, unit = printed(line, s.units.x_unit)
                    assert unit == s.units.x_unit and number == round(value + offset, 2)
                got = dict(zip(kinds, values))
                t, w = ev.truth, ev.p["width_K"]
                if ev.is_step:  # the tangent at the middle of a tanh step spans its width
                    expected = {"start": t["tg_C"] - w / 2, "middle": t["tg_C"], "end": t["tg_C"] + w / 2}
                    assert got[kinds[0]] == pytest.approx(expected[kinds[0]], abs=0.02)
                    seen.add(kinds[0])
                    continue
                subsets.add(tuple(kinds))
                assert got.get("start", t["onset_C"]) == t["onset_C"] and got.get("top", t["peak_C"]) == t["peak_C"]
                if "end" not in got:
                    continue
                if ev.p["skew"] == 0:  # a Gaussian: the end mirrors the onset about the top
                    assert got["end"] == pytest.approx(2 * t["peak_C"] - t["onset_C"], abs=0.02)
                    seen.add("gauss")
                else:  # the tail is on the high side
                    assert got["end"] - t["peak_C"] > t["peak_C"] - t["onset_C"]
                    seen.add("skewed")
    assert seen == {"start", "middle", "end", "gauss", "skewed"}
    assert ("start", "top", "end") in subsets and len(subsets) >= 4  # one or more, in this order


def test_on_cooling_the_start_is_on_the_hot_side():
    """A curve recorded on cooling (test-direction): its peak's start is the truth's onset, on the hot side, and its
    end is the onset on heating."""
    with with_test_mutators() as cfg:
        cfg = cfg_with(cfg, ["test-direction"], peak=["start", "top", "end"], step=["start"], events=["all"])
        cfg = cfg.set("base", event=["melting", "crystallization"])
        checked = 0
        for seed in range(8):
            s = make_plot(cfg, seed)
            (c,) = s.curves
            assert c.direction == "cooling"
            for ev in c.drawn_events:
                got = dict(zip(ev.info[MUT]["temperatures"][0], ev.info[MUT]["values_C"][0]))
                heating = generator.peak_answers(c.fine, ev.profile(c.fine))
                assert got.get("start", ev.truth["onset_C"]) == ev.truth["onset_C"] > ev.truth["peak_C"]
                if "end" in got:
                    assert got["end"] == pytest.approx(heating["onset_C"], abs=1e-9) and got["end"] < ev.truth["peak_C"]
                    checked += 1
        assert checked >= 3


def test_options_shape_the_text():
    cfg = cfg_with(peak=["top"], step=["middle"], events=["one per curve"])
    seen = set()
    for seed in range(10):
        s = make_plot(cfg.set(MUT, unit=["yes", "no"], decimals=[0, 2], rotation=["horizontal", "vertical"]), seed)
        v = s.runs[MUT].values
        unit, decimals, rotation = v["unit"][0], v["decimals"][0], v["rotation"][0]
        texts = event_texts(s)
        assert len(texts) == len(s.curves)  # one event per curve
        for t in texts.values():
            number, _, rest = t.get_text().partition(" ")
            assert (rest == s.units.x_unit) == (unit == "yes") and (rest == "") == (unit == "no")
            assert len(number.partition(".")[2]) == decimals
            assert t.get_rotation() == (90 if rotation == "vertical" else 0)
        seen.add((unit, rotation))
    assert len(seen) >= 3


def facing(s, ax, c, ev):
    """On the screen: whether a peak's top points up; for a step, whether the curve falls after it and whether
    "after" (higher temperature) is to the right."""
    to_screen = ax.transData.transform
    points = event_plot_points(s, c, ev)
    if not ev.is_step:
        return to_screen(points["peak"])[1] > to_screen(points["onset"])[1], None
    after = np.array([ev.truth["tg_C"] + 3 * ev.p["width_K"]])  # past the step, against its own baseline there
    x = s.units.x(after[0])
    with_step = to_screen((x, c.y_map(c.baseline_at(after) + ev.profile(after))[0]))
    without = to_screen((x, c.y_map(c.baseline_at(after))[0]))
    return with_step[1] < without[1], to_screen((x, 0))[0] > to_screen((s.units.x(ev.truth["tg_C"]), 0))[0]


@pytest.mark.parametrize("flip", [None, "test-printed", "test-invert-x"])
def test_texts_stand_on_the_side_the_event_faces(flip):
    with with_test_mutators() as cfg:
        cfg = cfg_with(cfg, [flip] if flip else [], events=["all"], rotation=["horizontal", "vertical"])
        cfg = cfg.set("test-printed", how=["sign"]).set("base", noise="low")
        for seed in range(5):
            s = make_plot(cfg, seed)
            assert s.spec.limits["y"].inverted == (flip == "test-printed")
            for (i, j), t in event_texts(s).items():
                c, ev = s.curves[i], s.curves[i].events[j]
                ax, r = t.axes, renderer_of(t)
                x, y = ax.transData.transform(t.xy)
                box = t.get_window_extent(r)
                up, right = facing(s, ax, c, ev)
                assert (box.y0 >= y - 1e-6) if up else (box.y1 <= y + 1e-6), (flip, seed)
                if ev.is_step:
                    assert (box.x0 >= x - 1e-6) if right else (box.x1 <= x + 1e-6), (flip, seed)
                else:
                    assert box.x0 < x < box.x1
                assert t.xy == event_plot_points(s, c, ev)["tg" if ev.is_step else "peak"]


def inside(t):
    """Whether a text's box lies inside the frame of its axes after the final layout."""
    r = renderer_of(t)
    box, frame = t.get_window_extent(r), t.axes.get_window_extent(r)
    return frame.x0 <= box.x0 and box.x1 <= frame.x1 and frame.y0 <= box.y0 and box.y1 <= frame.y1


def test_texts_stay_inside_the_frame():
    cfg = cfg_with(peak=["start", "top", "end"], events=["all"], rotation=["vertical"], unit=["yes"])
    widened = 0
    for seed in range(8):
        s = make_plot(cfg, seed)
        assert all(inside(t) for t in event_texts(s).values()), seed
        widened += s.spec.limits["y"].margins != (0.05, 0.05)
    assert widened >= 4


def test_room_only_for_texts_that_are_drawn():
    """With a limit cutting the data (test-limits: the top at the data's middle, no margin on the left), a text whose
    point is cut off is not drawn and asks for no room: a low margin grows only for a drawn text near that side of
    the frame (a text cut off used to push it to the cap, a whole data range)."""
    with with_test_mutators() as cfg:
        cfg = cfg_with(cfg, ["test-limits"], events=["all"]).set("base", noise="low")
        cut, made = 0, 0
        for seed in range(10):
            try:
                s = make_plot(cfg, seed)
            except PlotFailed:
                continue
            made += 1
            texts = list(event_texts(s).values())
            r = renderer_of(texts[0])
            frame = texts[0].axes.get_window_extent(r)
            drawn = [t.get_window_extent(r) for t in texts if t.get_window_extent(r).width > 1]
            cut += len(drawn) < len(texts)
            x_low, y_low = s.spec.limits["x"].margins[0], s.spec.limits["y"].margins[0]
            assert x_low < 1 and y_low < 1
            if x_low > 0:
                assert any(b.x0 - frame.x0 <= 0.15 * frame.width for b in drawn), seed
            if y_low > 0.1:
                assert any(b.y0 - frame.y0 <= 0.25 * frame.height for b in drawn), seed
            assert s.spec.limits["y"].limits[1] == s.info["middle"]  # the cut is kept
        assert made >= 8 and cut >= 3


def test_room_on_a_right_axis():
    """The last curve on a right axis (test-right-axis): its texts get room from that axis's y limits."""
    with with_test_mutators() as cfg:
        cfg = cfg_with(cfg, ["test-right-axis", "test-curves"], events=["all"], rotation=["vertical"])
        cfg = cfg.set("test-curves", k=[2, 3])
        on_right = 0
        for seed in range(8):
            s = make_plot(cfg, seed)
            for (i, _), t in event_texts(s).items():
                assert inside(t), seed
                on_right += s.curves[i].axes_name == "right"
        assert on_right >= 5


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
    cfg = cfg_with(more=["curve-count"], events=["all"]).set("base", noise="low").set("curve-count", count=[1, 2])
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
    for name, bad in (("decimals", [-1, 1]), ("peak", []), ("step", ["top"]), ("unit", ["maybe"]),
                      ("events", ["some"]), ("rotation", ["diagonal"])):
        with pytest.raises(ConfigError):
            load().set(MUT, **{name: bad})
