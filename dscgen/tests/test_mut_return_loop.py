"""Item 28, return-loop."""
import contextlib
import csv
import json

import numpy as np
import pytest

from dscgen import PlotFailed, MUTATORS, ConfigError, generate, load, make_plot
from dscgen.mutator import Mutator

from .helpers import with_test_mutators
from .test_points import check_scene

KEY = "return-loop"


def cfg_with(more=(), **values):
    values = {"gap": [0.3, 2.0], "shift": [0.05, 0.3], "length": [0.02, 0.2], "start": ["closed", "open"], **values}
    return load().only([KEY, *more]).set(KEY, **values)


def _boxes(scene, m):
    """After the final layout and after the words are kept apart: each direction word (text, its curve, box in display
    pixels) and each line's points in display pixels, by (curve, branch), in scene.info. Registered from a draw_labels
    callback that runs after the item's, so its draw_final callback comes after the item's."""
    def grab(scene, fig, axes):
        renderer = fig.canvas.get_renderer()
        scene.info["words"] = [(t.get_text(), scene.texts.owner(t)[0], tuple(t.get_window_extent(renderer).extents))
                               for t in scene.texts.artists("other") if t.get_text() in ("heating", "cooling")]
        scene.info["lines"] = {}
        for c in scene.curves:
            for line in c.lines:
                ax = axes[line.axes_name]
                xy = np.column_stack([np.concatenate([line.x, line.x]), np.concatenate([line.y, line.y_clean])])
                scene.info["lines"][(c.index, line.branch)] = ax.transData.transform(xy[np.isfinite(xy[:, 1])])
        scene.info["axes_box"] = tuple(axes["main"].get_window_extent(renderer).extents)
    scene.on("draw_labels", lambda scene, fig, axes: scene.on("draw_final", grab))


LOCAL = [Mutator(9301, "test-loop-boxes", "draw", {}, _boxes)]


@contextlib.contextmanager
def local(cfg, on=("test-loop-boxes",)):
    saved = {m.key: MUTATORS.get(m.key) for m in LOCAL}
    for m in LOCAL:
        MUTATORS[m.key] = m
    try:
        yield cfg.update({"mutators": {m.key: {"on": m.key in on, "p": 1} for m in LOCAL}})
    finally:
        for key, m in saved.items():
            if m is None:
                MUTATORS.pop(key, None)
            else:
                MUTATORS[key] = m


def test_rows_of_both_lines_with_their_directions_and_truths(tmp_path):
    cfg = cfg_with(["event-number", "curve-count"]).set("event-number", count=[1, 3]).set("curve-count", count=[1, 2])
    out = generate(cfg, 12, 300, tmp_path / "set")
    rows = list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))
    records = list(map(json.loads, open(out / "plots.jsonl", encoding="utf-8")))
    assert len(records) == 12
    peaks = steps = 0
    for rec in records:
        for c in rec["curves"]:
            (b,) = c["branches"]
            assert c["direction"] == "heating" and b["direction"] == "cooling" and b["color"] == c["color"]
            mine = [r for r in rows if int(r["seed"]) == rec["seed"] and int(r["curve"]) == c["index"]]
            fwd = [r for r in mine if r["branch"] == "0"]
            back = [r for r in mine if r["branch"] == "1"]
            assert len(fwd) == len(back) == c["n_events"] == b["n_events"]
            for r0, r1, ev in zip(fwd, back, b["events"]):
                assert r0["direction"] == "heating" and r1["direction"] == "cooling"
                assert r1["color"] == r0["color"] and r1["noise_sigma"] == r0["noise_sigma"]
                shift = ev["info"][KEY]["shift_K"][0]
                assert shift <= 0  # towards the cold edge
                if r0["event"] == "glass_transition":
                    steps += 1
                    assert r1["event"] == "glass_transition"
                    assert float(r1["tg_C"]) == pytest.approx(float(r0["tg_C"]) + shift, abs=0.02)
                    continue
                peaks += 1
                assert r0["event"] == "melting" and r1["event"] == "crystallization"
                o0, p0, o1, p1 = (float(r[k]) for r in (r0, r1) for k in ("onset_C", "peak_C"))
                assert o0 < p0 and o1 > p1  # cooling: the onset on the hot edge, which the recording meets first
                assert p1 == pytest.approx(p0 + shift, abs=0.011)
                assert o1 - p1 == pytest.approx(p0 - o0, abs=0.02)  # the mirrored leading edge
                # the same area, but for the tails below the 2 % reach, which the window's edges may cut differently
                assert float(r1["dH"]) == pytest.approx(float(r0["dH"]), rel=1e-2)
    assert peaks > 5 and steps > 1


def test_events_shift_by_the_share_of_their_free_path_in_order():
    cfg = cfg_with(["event-number", "cooling"], shift=[0.0, 0.95]).set("event-number", count=[1, 5])
    moved = 0
    for seed in range(16):
        s = make_plot(cfg, seed)
        delta = s.runs[KEY].values["shift"][0]
        w, margin = s.window, s.rules.margin_K
        for c in s.curves:
            (b,) = c.branches
            cooling = b.direction == "cooling"
            pairs = list(zip(c.drawn_events, b.drawn_events))  # both from the left, in the same order
            obstacle = w.start + margin if cooling else w.start + w.width - margin
            for orig, ev in (pairs if cooling else pairs[::-1]):  # from the edge the return line runs to
                left, right = orig.reach(w.width, 0.02)
                if not orig.is_step:
                    left, right = right, left  # mirrored
                if cooling:
                    path = max(orig.center - left - obstacle, 0.0)
                    assert ev.center == pytest.approx(orig.center - delta * path, abs=1e-9)
                    obstacle = ev.center + right
                else:
                    path = max(obstacle - orig.center - right, 0.0)
                    assert ev.center == pytest.approx(orig.center + delta * path, abs=1e-9)
                    obstacle = ev.center - left
                assert ev.reach(w.width, 0.02) == pytest.approx((left, right), abs=1e-12)
                x = np.linspace(-3, 3, 61) * orig.p["width_K"]
                mirror = -x if not orig.is_step else x
                assert ev.profile(ev.center + x) == pytest.approx(-orig.profile(orig.center + mirror), rel=1e-12,
                                                                  abs=1e-15)  # the same size, facing the other way
                moved += path > 1
    assert moved > 5


def test_return_events_do_not_overlap_and_stay_in_the_window():
    """Measured on each event's own profile (0.05 K grid), at the 2 % reach: no two events of a return line overlap and
    every one lies inside the window; with item 27 too, on curves recorded either way."""
    for more, n in ((["event-number"], 40), (["event-number", "cooling"], 40)):
        cfg = cfg_with(more, shift=[0.0, 0.95]).set("event-number", count=[2, 6])
        if "cooling" in more:
            cfg = cfg.set("cooling", scope=["per curve"])
        lines = 0
        for seed in range(n):
            s = make_plot(cfg, seed)
            w = s.window
            for c in s.curves:
                for line in c.lines:
                    ends = [(ev.center - l, ev.center + r) for ev in line.drawn_events
                            for l, r in [ev.measure_reach(w.width, 0.02)]]
                    assert all(a >= w.start - 1e-9 and b <= w.start + w.width + 1e-9 for a, b in ends), (seed, ends)
                    assert all(b0 <= a1 + 0.06 for (_, b0), (a1, _) in zip(ends, ends[1:])), (seed, line.branch, ends)
                    lines += line.branch
        assert lines == n


def test_peaks_are_placed_with_room_to_be_mirrored():
    cfg = cfg_with(["event-number"]).set("event-number", count=[2, 4]).set("base", event=["melting"])
    skewed = 0
    for seed in range(8):
        s = make_plot(cfg, seed)
        for ev in s.curves[0].drawn_events:
            left, right = ev.measure_reach(s.window.width, 0.02)
            assert ev.reach(s.window.width, 0.02) == pytest.approx((max(left, right),) * 2, abs=0.06)
            skewed += abs(left - right) > 0.5
    assert skewed


def test_crystallizations_on_heating_face_endo():
    cfg = cfg_with().set("base", event="crystallization")
    for seed in range(4):  # one event, placed as in the base: the same event turned endo
        s, b = make_plot(cfg, seed), make_plot(load().set("base", event="crystallization"), seed)
        (ev,), (ev0,) = s.curves[0].drawn_events, b.curves[0].drawn_events
        assert ev0.kind == "crystallization" and ev.kind == "melting" and ev.sign == -1
        assert np.array_equal(ev.profile(s.curves[0].fine), -ev0.profile(b.curves[0].fine))
        assert ev.info[KEY]["turned"] == ["crystallization"]
    cfg = cfg_with(["event-number"]).set("event-number", count=[2, 3]).set("base", event="crystallization")
    for seed in range(4):
        for ev in make_plot(cfg, seed).curves[0].drawn_events:
            assert ev.kind == "melting" and ev.sign == -1 and ev.info[KEY]["turned"] == ["crystallization"]
            assert ev.profile(np.linspace(ev.center - 30, ev.center + 30, 601)).max() <= 0


def test_lines_lie_apart_and_meet_at_the_turn():
    starts = set()
    for seed in range(16):
        s = make_plot(cfg_with(["event-number"]).set("event-number", count=[0, 3]), seed)
        gap, length = s.runs[KEY].values["gap"][0], s.runs[KEY].values["length"][0]
        (start,) = s.runs[KEY].values["start"]
        starts.add(start)
        (c,) = s.curves
        (b,) = c.branches
        h, W = c.highest.height, s.window.width
        n = len(c.baseline_parts)  # the curve's background, as it is, then the gap and the meeting parts
        assert all(a is b_ for a, b_ in zip(b.baseline_parts[:n], c.baseline_parts)) and len(b.baseline_parts) > n
        assert b.noise_model is c.noise_model and b.noise_sd == c.noise_sd
        T = c.T
        level = b.baseline_at(T) - c.baseline_at(T)  # the gap and the meeting parts
        far = (T - T[0] > length * W) & (T[-1] - T > length * W)
        assert np.allclose(level[far], gap * h, rtol=0, atol=1e-12 * h)  # the cooling line on the exo side
        scale = np.ptp(c.clean)
        assert b.clean[-1] == pytest.approx(c.clean[-1], abs=1e-9 * scale)  # they meet where the recording turns
        zone = T[-1] - T <= length * W
        assert np.all(np.diff(level[zone]) <= 1e-12 * h)  # from the full gap down to the meeting point, smoothly
        assert abs(np.diff(level[zone])[0]) < 0.01 * gap * h  # level where it joins the line
        if start == "closed":
            assert b.clean[0] == pytest.approx(c.clean[0], abs=1e-9 * scale)
        else:
            assert b.clean[0] - c.clean[0] > 0.5 * gap * h
            assert np.allclose(level[T - T[0] <= length * W], gap * h, rtol=0, atol=1e-12 * h)
    assert starts == {"closed", "open"}


def test_on_cooling_the_return_line_is_heating_and_lies_on_the_endo_side():
    cfg = cfg_with(["cooling", "event-number"]).set("cooling", direction=["cooling"]).set("event-number", count=[1, 3])
    for seed in range(6):
        s = make_plot(cfg, seed)
        (c,) = s.curves
        (b,) = c.branches
        assert c.direction == "cooling" and b.direction == "heating"
        T = c.T
        mid = np.abs(T - s.window.mid) < 1
        assert np.all(b.baseline_at(T[mid]) - c.baseline_at(T[mid]) < 0)
        assert b.clean[0] == pytest.approx(c.clean[0], abs=1e-9 * np.ptp(c.clean))  # the turn is the cold end
        for ev0, ev in zip(c.drawn_events, b.drawn_events):
            assert ev.center >= ev0.center  # shifted towards the hot edge
            if not ev.is_step:
                assert ev0.kind == "crystallization" and ev.kind == "melting"
                assert ev.truth["onset_C"] < ev.truth["peak_C"] and ev0.truth["onset_C"] > ev0.truth["peak_C"]


def test_each_line_is_marked_by_its_word_outside_the_loop():
    cfg = cfg_with(["event-number", "curve-count"]).set("event-number", count=[1, 2]).set("curve-count", count=[1, 2])
    cfg = cfg.set("base", noise="low")
    with local(cfg) as cfg:
        n = 0
        for seed in range(8):
            s = make_plot(cfg, seed)
            assert len(s.info["words"]) == 2 * len(s.curves)
            lines = s.info["lines"]
            for text, curve, (x0, y0, x1, y1) in s.info["words"]:
                for (i, branch), pts in lines.items():
                    if i != curve:
                        continue
                    inside = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
                    assert not inside.any(), (seed, text, branch)  # clear of both lines of its loop
                ax = s.info["axes_box"]
                assert ax[1] <= y0 and y1 <= ax[3]
                n += 1
            for c in s.curves:
                assert c.info[KEY]["mark"] == ["word"] and c.branches[0].info[KEY]["mark"] == ["word"]
                assert {t.get_text() for t in s.texts.artists("other", curve=c.index)} == {"heating", "cooling"}
                assert {t.get_color() for t in s.texts.artists("other", curve=c.index)} == {c.color}
        assert n >= 16
        made = 0
        for seed in range(3):  # item 84 applied marks every line instead
            try:
                s = make_plot(cfg.set("direction-arrow", on=True, kind="word", heating="heating", cooling="cooling"), seed)
            except PlotFailed as error:
                assert "a direction word cannot fit near its line's start" in str(error)
                continue
            made += 1
            words = s.texts.artists("other")
            lines = [line for c in s.curves for line in c.lines]
            assert len(s.info["words"]) == len(words) == len(lines)
            marked = []
            for line in lines:
                (word,) = line.direction_marks
                assert word in words and word.get_text() == line.direction
                assert s.texts.owner(word) == (line.index, None)
                assert line.info["direction-arrow"]["word"] == [word.get_text()]
                assert "mark" not in line.info.get(KEY, {})
                marked.append(word)
            assert len(set(marked)) == len(lines)
        assert made >= 2  # seed 1 has no clear place for the direction word


def test_item_28_owns_both_loop_marks_when_item_27_sets_directions():
    cfg = cfg_with(["cooling", "curve-count"]).set("cooling", scope=["per curve"]).set("curve-count", count=[2, 3])
    mixed = 0
    for seed in range(10):
        s = make_plot(cfg, seed)
        mixed += len({c.direction for c in s.curves}) > 1
        for c in s.curves:
            words = s.texts.artists("other", curve=c.index)
            assert len(words) == 2 and sorted(word.get_text() for word in words) == ["cooling", "heating"]
            marked = []
            for line in c.lines:
                (word,) = line.direction_marks
                assert word in words and word.get_text() == line.direction
                assert s.texts.owner(word) == (line.index, None)
                assert line.info[KEY]["mark"] == ["word"]
                assert "mark" not in line.info.get("cooling", {})
                marked.append(word)
            assert set(marked) == set(words)
    assert mixed


def test_points_on_the_drawn_lines():
    cfg = cfg_with(["event-number"]).set("event-number", count=[1, 4]).set("base", noise="low")
    for seed in range(8):
        s = make_plot(cfg, seed)
        assert check_scene(s) == 2 * len(s.curves[0].drawn_events)  # the return line's points too


def test_warns_on_lopsided_peaks_with_many_events():
    def warnings(more, count):
        text = cfg_with(more).set("event-number", count=count).check()
        return [line for line in text.splitlines() if "WARNING" in line and "for its mirror" in line]
    assert len(warnings(["event-number", "peak-skew"], [0, 4])) == 1
    (line,) = warnings(["event-number", "peak-skew", "peak-foot-left"], [1, 5])
    assert "peak-skew and peak-foot-left with up to 5 events" in line
    assert "longer side on both" in line and "minimum widths" in line
    assert warnings(["event-number", "peak-foot-left"], [1, 3]) == []
    assert warnings(["event-number"], [1, 5]) == [] and warnings(["peak-skew"], [1, 5]) == []


def test_limits():
    for name, bad in (("gap", 0), ("shift", [0.2, 1.0]), ("shift", -0.1), ("length", 0.5), ("length", 0),
                      ("start", ["half"])):
        with pytest.raises(ConfigError):
            cfg_with(**{name: bad})
    cfg_with(gap=[2, 2], shift=[0, 0], length=[0.49, 0.49], start="open")  # the edges inside the limits


def test_other_draws_stay():
    with with_test_mutators() as cfg:
        for seed in range(5):
            a = make_plot(cfg.only(["test-float"]), seed)
            b = make_plot(cfg.only(["test-float", KEY]), seed)
            assert a.runs["test-float"].values == b.runs["test-float"].values
            assert a.knobs == b.knobs and a.mass_mg == b.mass_mg and a.window.mid == b.window.mid
            assert np.array_equal(a.curves[0].noise_values, b.curves[0].noise_values)
