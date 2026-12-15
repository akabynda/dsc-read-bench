"""Item 89, result-block; and the text items 74-89 together."""
import csv
import io
import json
import re

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Rectangle
from PIL import Image

from dscgen import MUTATORS, ConfigError, PlotFailed, generate, load, make_plot
from dscgen.labels import covered_points
from dscgen.mutator import Mutator

from .helpers import ink

MUT = "result-block"
EVENTS = ["melting", "crystallization", "glass_transition"]


def cfg_with(cfg=None, more=(), **values):
    cfg = load() if cfg is None else cfg
    return (cfg.only([MUT, "event-number", *more]).set("event-number", count=[1, 3]).set("base", event=EVENTS)
            .set(MUT, **values))


def renderer_of(artist):
    """A renderer for an artist of a closed figure (pyplot leaves it a canvas that cannot draw)."""
    fig = artist.figure
    if not hasattr(fig.canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    return fig.canvas.get_renderer()


def rows_from_top(s):
    """The block's rows from the top of the screen down, each its cells from left to right."""
    cells = s.texts.artists("corner texts")
    r = renderer_of(cells[0])
    rows = {}
    for t in cells:  # the cells of a row stand at one height
        rows.setdefault(round(t.xyann[1], 9), []).append(t)
    rows = sorted(rows.values(), key=lambda row: -row[0].get_window_extent(r).y1)
    return [sorted(row, key=lambda t: t.get_window_extent(r).x0) for row in rows]


def edges(row, k):
    """Left and right edge (pixels) of a row's cell k."""
    box = row[k].get_window_extent(renderer_of(row[k]))
    return box.x0, box.x1


def right_answers(s, i, j, decimals):
    """Onset, peak (the x axis's unit) and area of curve i's event j, as printed."""
    t, x = s.curves[i].events[j].truth, s.units.x
    return [f"{x(t['onset_C']):.{decimals}f}", f"{x(t['peak_C']):.{decimals}f}", f"{t['dH']:.{decimals}f}"]


def test_lines_on_one_peak():
    cfg = cfg_with(more=["curve-count"], form=["lines"]).set("curve-count", count=[1, 3])
    for seed in range(8):
        s = make_plot(cfg, seed)
        v = s.runs[MUT].values
        if not v:  # no peak on the plot
            assert not s.texts.artists("corner texts")
            continue
        rows = rows_from_top(s)
        (owner,) = {s.texts.owner(t) for row in rows for t in row}
        assert not s.curves[owner[0]].events[owner[1]].is_step
        numbers = right_answers(s, *owner, v["decimals"][0])
        assert len(rows) == (3 if v["numbers"][0] == "onset, peak and area" else 2)
        units = [s.units.x_unit, s.units.x_unit, "J/g"]
        for row, name, number, unit in zip(rows, ["Onset", "Peak", "Area"], numbers, units):
            assert [t.get_text() for t in row] == [name, number, unit]
            assert {t.get_fontfamily()[0] for t in row} == {"monospace"}
        for k, side in ((0, 0), (1, 1), (2, 0)):  # names and units start in one column, numbers end in one
            assert len({round(edges(row, k)[side], 6) for row in rows}) == 1


def test_a_table_names_its_rows_only_when_the_names_are_shown():
    cfg = cfg_with(more=["curve-count"], form=["table"], numbers=["onset, peak and area"])
    cfg = cfg.set("curve-count", count=[2, 4])
    rows_seen, named = 0, set()
    for seed in range(10):
        s = make_plot(cfg, seed)
        v = s.runs[MUT].values
        with_peaks = [c for c in s.curves if any(not ev.is_step for ev in c.drawn_events)]
        if not with_peaks:
            assert not v and not s.texts.artists("corner texts")
            continue
        shown = bool(s.layout["legend"])  # the curves' names are on the plot only in the legend here
        assert v["names"] == [shown]
        header, *rows = rows_from_top(s)
        unit = s.units.x_unit
        assert [t.get_text() for t in header] == [""] * shown + [f"Onset, {unit}", f"Peak, {unit}", "Area, J/g"]
        assert {s.texts.owner(t) for t in header} == {(None, None)}
        assert [s.texts.owner(row[0])[0] for row in rows] == [c.index for c in with_peaks]
        for row in rows:
            i, j = s.texts.owner(row[0])
            assert {s.texts.owner(t) for t in row} == {(i, j)}
            assert [t.get_text() for t in row] == [s.curves[i].name] * shown + right_answers(s, i, j, v["decimals"][0])
        table = [header, *rows]
        for k in range(len(header)):  # names start in one column, numbers end in one
            side = 0 if shown and k == 0 else 1
            assert len({round(edges(row, k)[side], 6) for row in table}) == 1
        rows_seen += len(rows)
        named.add(shown)
    assert rows_seen >= 8 and named == {True, False}


def _serif(scene, m):
    scene.texts.style("corner texts", fontfamily="serif")


SERIF = Mutator(9304, "test-serif-corners", "draw", {}, _serif)


def test_columns_line_up_in_another_font():
    """A styling item giving the corner texts a proportional font: the columns still line up."""
    cfg = cfg_with(more=["curve-count"], form=["table"]).set("curve-count", count=[3, 3])
    MUTATORS[SERIF.key] = SERIF
    try:
        cfg = cfg.update({"mutators": {SERIF.key: {"on": True, "p": 1}}})
        for seed in range(4):
            s = make_plot(cfg, seed)
            table = rows_from_top(s)
            assert {t.get_fontfamily()[0] for row in table for t in row} == {"serif"}
            for k in range(len(table[0])):
                side = 0 if s.runs[MUT].values["names"] == [True] and k == 0 else 1
                assert len({round(edges(row, k)[side], 6) for row in table}) == 1
            assert all(edges(row, k)[1] < edges(row, k + 1)[0] for row in table for k in range(len(row) - 1)
                       if row[k].get_text())  # the cells of a row keep apart
    finally:
        MUTATORS.pop(SERIF.key)


def test_no_peak_no_block_and_a_frame_round_the_block():
    s = make_plot(cfg_with().set("base", event=["glass_transition"]), 0)
    assert s.runs[MUT].values == {} and not s.texts.artists("corner texts")
    cfg = cfg_with(frame=["yes"]).set("base", event=["melting", "crystallization"])
    for seed in range(4):
        s = make_plot(cfg, seed)
        lines = s.texts.artists("corner texts")
        ax, r = lines[0].axes, renderer_of(lines[0])
        (frame,) = [a for a in ax.patches if isinstance(a, Rectangle)]
        fig = ax.figure
        x0, y0 = frame.get_x(), frame.get_y()
        box = fig.transFigure.transform([[x0, y0], [x0 + frame.get_width(), y0 + frame.get_height()]])
        for t in lines:
            b = t.get_window_extent(r)
            assert box[0][0] < b.x0 and b.x1 < box[1][0] and box[0][1] < b.y0 and b.y1 < box[1][1]
        corner = s.runs[MUT].values["corner"][0]
        assert corner in s.spec.corners_taken


def test_limits():
    for name, bad in (("form", ["list"]), ("numbers", ["onset"]), ("decimals", [-1, 0]), ("frame", ["none"])):
        with pytest.raises(ConfigError):
            load().set(MUT, **{name: bad})


def test_strip_rates_stay_at_their_starts_when_the_table_moves():
    keys = ["curve-count", "event-number", "noise-along", "range-place", "scan-rate", "title-along",
            "axis-text-color", "cut-tip", "exo-visible", "strips", "event-word", "event-arrow",
            "plot-title-visible", "mass-text", "rate-text", "result-block", "inset", "font-size", "page-text"]
    cfg = load().only(keys).set("curve-count", count=7).set("event-number", count=[0, 8])
    s = make_plot(cfg, 400010151)
    fig = s.curves[0].handle.figure
    main = fig.axes[0]
    frame, = [a for a in main.patches if isinstance(a, Rectangle)]
    cells = [a for a in s.texts.artists("corner texts") if a.get_fontfamily() == ["monospace"]]
    assert len(cells) == 14 and "Onset, K" in {t.get_text() for t in cells}
    assert s.runs[MUT].values["corner"] == ["lower left"]
    assert {s.texts.owner(t)[0] for t in cells} == {None, 0, 1, 2, 3, 4, 5}
    FigureCanvasAgg(fig)
    for dpi in (100, s.spec.dpi):
        fig.set_dpi(dpi)
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        block = frame.get_window_extent(r)
        centre = main.transAxes.inverted().transform((block.p0 + block.p1) / 2)
        assert all(0 < v < 0.5 for v in centre)
        for t in cells:
            cell = t.get_window_extent(r)
            assert block.contains(*cell.p0) and block.contains(*cell.p1)
            assert not any(cell.y0 < c.handle.axes.bbox.y0 < cell.y1 for c in s.curves)
        for c in s.curves:
            rate, = [t for t in s.texts.artists("other", curve=c) if t.get_text() == "5 K/min"]
            box, strip = rate.get_window_extent(r), c.handle.axes.bbox
            assert rate.xy == pytest.approx((c.x[0], c.y[0]))
            assert rate.axes is c.handle.axes and strip.contains(*box.p0) and strip.contains(*box.p1)
            assert not box.overlaps(block)


ITEMS = ["text-backing", "event-temperature", "event-heat", "event-word", "event-letter", "event-arrow",
         "direction-arrow", "plot-title-visible", "mass-text", "rate-text", "sample-name", "result-block"]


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


def test_items_74_to_89_together(tmp_path):
    """All twelve together. Save overlaps with warnings, reject clipped text and check points on ink."""
    word_failure = "a direction word cannot fit near its line's start without crossing a drawn line"

    def expected_skip(reason):
        return reason == word_failure or re.fullmatch(
            r"panel 0: an event text leaves the frame of its axes or overlaps another mark "
            r"after fitting [1-9][0-9]* labels with a 2 pt gap \([1-9][0-9]* allowed formats tried\)",
            reason) is not None

    cfg = load().only(ITEMS + ["event-number", "curve-count"])
    out = generate(cfg, 20, 300, tmp_path / "set")
    records = list(map(json.loads, open(out / "plots.jsonl", encoding="utf-8")))
    failed = list(csv.DictReader(open(out / "failed.csv", encoding="utf-8")))
    rows = list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run["strict"] is False and (run["written"], run["failed"], run["warned"]) == (11, 9, 10)
    assert len(records) + len(failed) == 20 and len(records) >= 7 and rows

    # Canvas height at 100 dpi and the first clipped text. The reported pixel counts from the bottom.
    clipped = {300: (450, "crystallization"), 301: (400, "16"), 304: (400, "Tm"), 307: (400, "10 °C min⁻¹"),
               308: (500, "crystallization"), 310: (500, "Z"), 312: (450, "10 °C/min"), 314: (450, "Curve 1"),
               316: (450, "crystallization")}
    assert [int(f["seed"]) for f in failed] == list(clipped)
    for f in failed:
        height, label = clipped[int(f["seed"])]
        edge = re.fullmatch(r"text outside canvas at 100 dpi \(\d+, (\d+)\) px: panel 0 main (.+)", f["reason"])
        assert edge and int(edge[1]) >= height and edge[2] == repr(label), f

    assert [rec["seed"] for rec in records] == [s for s in range(300, 320) if s not in clipped]
    assert all(rec["mutators"][key]["applied"] for rec in records for key in ITEMS)
    for rec in records:
        seed, warnings = rec["seed"], rec["layout_warnings"]
        assert (out / rec["path"]).is_file() and set(ITEMS) <= set(rec["applied_keys"])
        assert all(w["panel"] == 0 and w["reason"] for w in warnings)
        codes = [] if seed == 319 else ["text-curve"]
        if seed in (302, 303, 305, 311, 317, 318):
            codes.append("text-arrow")
        if seed == 303:  # Both fits exhausted their options, but every label stayed on the canvas.
            codes.extend(["event-fit", "direction-fit", "text-collision", "text-tick", "text-legend",
                          "text-legend-sample"])
            reasons = {w["code"]: w["reason"] for w in warnings}
            assert reasons["direction-fit"] == word_failure
            assert reasons["event-fit"] == (
                "panel 0: an event text leaves the frame of its axes or overlaps another mark "
                "after fitting 84 labels with a 2 pt gap (64 allowed formats tried)")
        assert sorted(w["code"] for w in warnings) == sorted(codes), seed
    assert [(int(r["seed"]), r["path"], int(r["curve"]), int(r["event_number"]), r["layout_warning"])
            for r in rows] == [(r["seed"], r["path"], c["index"], j, "0" if r["seed"] == 319 else "1")
                               for r in records for c in r["curves"] for j in range(c["n_events"])]

    low = cfg.set("base", noise="low").set("curve-count", count=[1, 2]).set("event-number", count=[1, 3])
    checked = 0
    for seed in range(8):
        try:
            checked += points_on_ink(make_plot(low, seed))
        except PlotFailed as e:
            assert expected_skip(str(e))
    assert checked >= 8
