"""Item 22, line-breaks."""
import csv
import io

import numpy as np
import pytest
from PIL import Image

from dscgen import MUTATORS, ConfigError, generate, load, make_plot
from dscgen.labels import columns, record, rows
from dscgen.mutators.line_breaks import cut_line, in_break, place_breaks
from dscgen.scene import Curve

from .helpers import ink, with_test_mutators
from .test_points import check_scene


def cfg_with(number, length):
    return load().only(["line-breaks"]).set("line-breaks", number=number, length=length)


def test_cut_line_cuts_exactly_at_the_ends_of_a_break():
    x = np.arange(0, 10.0)  # coarse: a break between two points hides part of a segment
    y = x * 2
    cx, cy = cut_line(x, y, [(2.5, 3.25), (6, 8)])
    vis = ~np.isnan(cx)
    assert list(cx[vis]) == [0, 1, 2, 2.5, 3.25, 4, 5, 6, 8, 9]  # points inside (3 and 7) hidden, ends added
    assert np.allclose(cy[vis], cx[vis] * 2) and np.isnan(cy).sum() == 2


def test_place_breaks_do_not_overlap_and_have_their_lengths():
    rng = np.random.default_rng(0)
    for _ in range(200):
        lengths = [5.0, 1.0, 12.0, 3.0]
        gaps = place_breaks(rng, 100.0, 200.0, lengths)
        assert [b - a for a, b in gaps] == pytest.approx(lengths)
        assert all(100 <= a and b <= 200 for a, b in gaps)
        assert all(g1[1] <= g2[0] + 1e-9 for g1, g2 in zip(gaps, gaps[1:]))


def test_number_and_lengths_of_the_breaks_in_the_drawn_line():
    for seed in range(8):
        s = make_plot(cfg_with([1, 4], [0.01, 0.06]), seed)
        (c,) = s.curves
        n = s.runs["line-breaks"].values["number"][0]
        lengths = s.runs["line-breaks"].values["length"]
        assert 1 <= n <= 4 and len(lengths) == n and all(0.01 <= v <= 0.06 for v in lengths)
        (line,) = s.spec.lines
        nan = np.isnan(line.y)
        assert nan.sum() == n  # one separator per break: n breaks, none at the very ends
        before, after = line.x[np.flatnonzero(nan) - 1], line.x[np.flatnonzero(nan) + 1]
        assert sorted(after - before) == pytest.approx(sorted(v * s.window.width for v in lengths))
        # the visible pieces are the base line's data and nothing else
        base = make_plot(load(), seed).spec.lines[0]
        ok = ~nan
        assert np.allclose(line.y[ok], np.interp(line.x[ok], base.x, base.y))


def test_only_the_line_changes_and_the_axes_keep_their_limits():
    for seed in range(5):
        s, b = make_plot(cfg_with([2, 3], [0.05, 0.3]), seed), make_plot(load(), seed)
        assert s.geometry == b.geometry  # limits, axes box, ticks
        assert np.array_equal(s.image.xy, b.image.xy)  # every labelled point as without breaks
        (c,), (cb,) = s.curves, b.curves
        assert np.array_equal(c.noisy, cb.noisy) and c.drawn_events[0].truth == cb.drawn_events[0].truth
        assert np.array_equal(c.y, cb.y) and np.array_equal(c.x, cb.x)  # the curve's data keep their values


def test_breaks_are_open_and_shared_by_both_lines():
    curve = Curve(0, "low", "flat")
    branch = curve.add_branch("cooling")
    assert in_break(branch, 15) is None
    curve.info["line-breaks"] = {"gaps_C": [[(10, 20)]]}
    for line in curve.lines:
        assert [in_break(line, t) for t in (None, 10, 15, 20)] == [None, 0, 1, 0]


@pytest.mark.parametrize("seed, more", [(0, []), (6, ["return-loop"])])
def test_gaps_follow_the_final_unit_on_both_lines(seed, more):
    s = make_plot(load().only(["line-breaks", "x-unit", *more]), seed)
    assert (s.knobs["units"] == "C_mW") != (s.units.x_unit == "°C")
    (c,) = s.curves
    expected = c.info["line-breaks"]["gaps_C"][0]
    for spec in s.spec.lines:
        line = c.lines[spec.branch]
        x = spec.x - (273.15 if s.units.x_unit == "K" else 0)
        i = np.flatnonzero(np.isnan(x))
        np.testing.assert_array_equal(i, np.flatnonzero(np.isnan(spec.y)))
        np.testing.assert_allclose(x[[0, -1]], line.T[[0, -1]], rtol=0, atol=1e-9)
        np.testing.assert_allclose(np.column_stack([x[i - 1], x[i + 1]]), expected, rtol=0, atol=1e-9)
        for ev in line.drawn_events:
            for kind in ("peak", "tg", "onset"):
                t = ev.truth[f"{kind}_C"]
                if t is not None:
                    assert ev.extra[f"{kind}_in_break"] == int(any(x[j - 1] < t < x[j + 1] for j in i))
        keep = np.isfinite(x)
        np.testing.assert_allclose(spec.y[keep], np.interp(spec.x[keep], line.x, line.y))


@pytest.mark.parametrize("seed, point, hit", [(2, "peak", 1), (5, "tg", 0), (16, "tg", 1)])
def test_gap_flags_in_both_exports_include_return_line(seed, point, hit):
    s = make_plot(load().only(["line-breaks", "return-loop"]), seed)
    data = record(s, "x.png")["curves"][0]
    gaps = data["info"]["line-breaks"]["gaps_C"][0]
    labels = rows(s, "x.png", columns(MUTATORS))
    assert [r["branch"] for r in labels] == [0, 1]
    for row, line in zip(labels, [data, *data["branches"]]):
        (ev,) = line["events"]
        for kind in ("onset", "peak", "tg"):
            t = row[f"{kind}_C"]
            want = None if t is None else int(any(a < t < b for a, b in gaps))
            key = f"{kind}_in_break"
            assert row[key] == ev["extra"][key] == want
    assert labels[1][f"{point}_in_break"] == hit


def test_the_image_differs_only_in_the_breaks():
    for seed in range(4):
        s, b = make_plot(cfg_with([1, 3], [0.05, 0.15]), seed), make_plot(load(), seed)
        a1 = ink(Image.open(io.BytesIO(s.output)))
        a0 = ink(Image.open(io.BytesIO(b.output)))
        cols = np.flatnonzero((np.abs(a1 - a0) > 0.2).any(axis=0))
        assert cols.size
        pts = dict(zip(s.points["names"], s.image.xy))
        left, right = pts[("box_tl",)][0], pts[("box_tr",)][0]
        x0, x1 = s.geometry["xlim"]
        gaps = s.curves[0].info["line-breaks"]["gaps_C"][0]
        spans = [(left + (s.units.x(a) - x0) / (x1 - x0) * (right - left),
                  left + (s.units.x(t) - x0) / (x1 - x0) * (right - left)) for a, t in gaps]
        for col in cols:
            assert any(a - 4 <= col <= t + 4 for a, t in spans), (seed, col, spans)


def test_a_point_in_a_break_is_still_recorded(tmp_path):
    cfg = cfg_with([2, 2], [0.45, 0.49])
    hit = 0
    for seed in range(16):
        s = make_plot(cfg, seed)
        (ev,) = s.curves[0].drawn_events
        top = "tg" if ev.is_step else "peak"
        x = ev.plot_points[top][0]
        if any(a < x < b for a, b in [(s.units.x(a), s.units.x(b)) for a, b in s.curves[0].info["line-breaks"]["gaps_C"][0]]):
            hit += 1
            assert ev.truth["tg_C" if ev.is_step else "peak_C"] is not None
    assert hit >= 3
    out = generate(cfg, 10, 40, tmp_path / "set")
    rows = list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))
    assert len(rows) == 10 and all(r["peak_x"] or r["tg_x"] for r in rows)
    assert all(r["onset_C"] or r["tg_C"] for r in rows)


def test_each_curve_has_its_own_breaks():
    with with_test_mutators() as cfg:
        cfg = cfg.only(["line-breaks", "test-curves"]).set("test-curves", k=[3, 3])
        cfg = cfg.set("line-breaks", number=[1, 3], length=[0.02, 0.1])
        for seed in range(4):
            s = make_plot(cfg, seed)
            v = s.runs["line-breaks"].values
            assert len(v["number"]) == 3
            by_curve = {line.curve: np.isnan(line.y).sum() for line in s.spec.lines}
            assert [by_curve[i] for i in range(3)] == v["number"]


def test_in_break_columns_tell_which_points_fall_into_a_break(tmp_path):
    cfg = cfg_with([2, 3], [0.1, 0.3])
    out = generate(cfg, 10, 70, tmp_path / "set")
    rows = list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))
    assert len(rows) == 10 and {"onset_in_break", "peak_in_break", "tg_in_break"} <= set(rows[0])
    seen = set()
    for r in rows:
        s = make_plot(cfg, int(r["seed"]))
        (ev,) = s.curves[0].drawn_events
        gaps = s.curves[0].info["line-breaks"]["gaps_C"][0]
        for kind in ("onset", "peak", "tg"):
            t = ev.truth[f"{kind}_C"]
            if t is None:
                assert r[f"{kind}_in_break"] == ""  # a step has no onset or peak, a peak has no Tg
            else:
                want = any(a < t < b for a, b in gaps)
                assert r[f"{kind}_in_break"] == str(int(want))
                seen.add((kind, want))
    assert {("peak", True), ("peak", False)} <= seen


def test_breaks_that_hide_the_whole_recorded_curve_fail_the_plot():
    from dscgen import PlotFailed
    cfg = load().only(["record-step", "line-breaks"]).set("record-step", step=[0.5, 0.5]).set(
        "line-breaks", number=[2, 2], length=[0.49, 0.49])
    failed = 0
    for seed in range(14):
        try:
            s = make_plot(cfg, seed)
        except PlotFailed:
            failed += 1
            continue
        assert any(np.isfinite(line.y).any() for line in s.spec.lines)
    assert failed >= 1


def test_points_are_on_the_drawn_line_where_it_is_drawn():
    cfg = cfg_with([1, 3], [0.01, 0.05]).set("base", noise="low")
    n = 0
    for seed in range(8):
        s = make_plot(cfg, seed)
        gaps = [(s.units.x(a), s.units.x(b)) for a, b in s.curves[0].info["line-breaks"]["gaps_C"][0]]
        top = [(name, xy) for name, xy in zip(s.points["names"], s.image.xy) if name[0] in ("peak", "tg")]
        if any(a < s.curves[0].drawn_events[0].plot_points[nm[0]][0] < b for a, b in gaps for nm, _ in top):
            continue  # this one is in a break: nothing to see there
        n += check_scene(s)
    assert n >= 4


def test_limits():
    for number, length in (([0, 2], [0.1, 0.2]), ([1, 2], [0, 0.2]), ([1, 2], [0.1, 0.5]), ([1, 3], [0.1, 0.4]),
                           ([1, 2.5], [0.1, 0.2])):
        with pytest.raises(ConfigError):
            cfg_with(number, length)
    cfg_with([1, 2], [0.01, 0.49])  # 2 · 0.49 < 1


def test_all_five_noise_and_record_mutators_with_several_events_and_curves():
    from dscgen import PlotFailed

    from .test_points import ink_near
    cfg = load().only(["noise-level", "noise-along", "noise-grain", "record-step", "line-breaks", "event-number",
                       "curve-count"]).set("base", noise="low")
    cfg = (cfg.set("noise-level", sigma=[0, 0.002]).set("event-number", count=[1, 3])
           .set("curve-count", count=[1, 3]).set("record-step", step=[0.05, 0.3]))
    made = on_ink = 0
    for seed in range(10):
        try:
            s = make_plot(cfg, seed)
        except PlotFailed:
            continue
        made += 1
        a = ink(Image.open(io.BytesIO(s.output)))
        pts = dict(zip(s.points["names"], s.image.xy))
        left, right = pts[("box_tl",)][0], pts[("box_tr",)][0]
        x0, x1 = s.geometry["xlim"]
        for (kind, *where), (x, y) in pts.items():
            if kind not in ("peak", "tg"):  # the onset lies on the extended baseline, not on the line
                continue
            c = s.curves[where[0]]
            ev = c.drawn_events[where[1]]
            data_x = ev.plot_points[kind][0]
            if any(s.units.x(g0) < data_x < s.units.x(g1) for g0, g1 in c.info["line-breaks"]["gaps_C"][0]):
                continue  # in a break: recorded, but there is no ink
            assert ink_near(a, x, y, r=3) > 0.5, (seed, kind, where)
            on_ink += 1
        assert all(np.all(np.diff(c.T) > 0) for c in s.curves)
    assert made >= 8 and on_ink >= 8
