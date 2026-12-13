"""Item 101, zoom-fragment; and the items 28, 29, 34, 77, 98, 99 and 101 together."""
import contextlib
import csv
import io
import json

import numpy as np
import pytest
from matplotlib.colors import to_hex
from PIL import Image

from dscgen import MUTATORS, ConfigError, PlotFailed, generate, load, make_plot
from dscgen.labels import columns, rows
from dscgen.mutator import Mutator

from .helpers import ink, with_test_mutators

KEY = "zoom-fragment"
KEPT = ("seed", "curve", "branch", "event_number", "n_events", "event", "direction", "onset_C", "peak_C", "dH", "tg_C",
        "event_y", "mass_mg", "color", "label", "noise_sigma", "axis", "panel", "xlim0", "xlim1")


def cfg_with(more=(), **values):
    values = {"magnification": [2, 4], "length": [2, 4], "frame": ["yes", "no"], "arrow": ["yes", "no"], **values}
    return load().only([KEY, *more]).set(KEY, **values)


def _grab(scene, m):
    """After the final layout, in scene.info: display pixels per data unit of the fragment and of the main axes, the
    fragment's box in main data units, its patches, texts and the arrows drawn on the main axes."""
    def grab(scene, fig, axes):
        fig.canvas.draw()  # the fragment's place as its locator sets it on drawing
        main, a = axes["main"], axes[KEY]
        scale = lambda ax: np.abs(np.diff(ax.transData.transform([[0, 0], [1, 1]]), axis=0))[0]  # noqa: E731
        scene.info["scales"] = (scale(main).tolist(), scale(a).tolist())
        corners = main.transData.inverted().transform(a.get_window_extent().get_points())
        scene.info["box"] = np.sort(corners, axis=0).ravel().tolist()  # x0, y0, x1, y1
        scene.info["ylim"] = sorted(main.get_ylim())
        scene.info["patches"] = [(to_hex(pt.get_facecolor()), pt.get_linewidth(), pt.get_linestyle(), pt.get_zorder())
                                 for pt in a.patches]
        scene.info["texts"] = [t.get_text() for t in a.texts]
        scene.info["arrows"] = [t for t in main.texts if getattr(t, "arrow_patch", None) is not None]
        scene.info["axis_on"] = a.axison
        scene.info["background"] = to_hex(main.get_facecolor())
    scene.on("draw_final", grab)


LOCAL = [Mutator(9351, "test-fragment-grab", "draw", {}, _grab)]


@contextlib.contextmanager
def local(cfg, on=("test-fragment-grab",)):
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


def test_the_piece_magnified_above_or_below_its_place():
    cfg = cfg_with(["event-number", "curve-count"]).set("event-number", count=[1, 3]).set("curve-count", count=[1, 2])
    sides, frames, arrows, backgrounds = set(), set(), set(), set()
    with local(cfg) as cfg:
        for seed in range(16):
            s = make_plot(cfg, seed)
            v = s.runs[KEY].values
            (curve, branch, j), (M,), (r,) = v["event"][0], v["magnification"], v["length"]
            line = s.curves[curve].lines[branch]
            ev = line.drawn_events[j]
            (lo, hi), (side,) = v["stretch_C"][0], v["side"]
            assert lo == pytest.approx(max(ev.center - r * ev.p["width_K"] / 2, line.T[0]))
            assert hi == pytest.approx(min(ev.center + r * ev.p["width_K"] / 2, line.T[-1]))
            (mx, my), (fx, fy) = s.info["scales"]
            assert fx == pytest.approx(mx, rel=1e-6) and fy == pytest.approx(M * my, rel=1e-6)  # M times taller
            x0, y0, x1, y1 = s.info["box"]
            piece = (line.T >= lo) & (line.T <= hi)
            ys = line.y[piece]
            assert y0 > ys.max() if side == "above" else y1 < ys.min()  # right above or below the piece
            T = line.T[piece]
            assert x0 == pytest.approx(s.units.x(T[0])) and x1 == pytest.approx(s.units.x(T[-1]))
            ylim = s.info["ylim"]
            assert ylim[0] < y0 and y1 < ylim[1]  # inside the axes
            assert not s.info["axis_on"] and s.info["texts"] == [f"×{M:.1f}"]
            (frame,), (arrow,) = v["frame"], v["arrow"]
            ((face, lw, ls, zorder),) = s.info["patches"]  # a white patch behind the piece, framed or not
            assert face == s.info["background"] and zorder < 2  # the axes' own background, white or #f7f7f7
            assert (lw, ls) == ((1, "--") if frame == "yes" else (0, ls))
            backgrounds.add(face)
            assert len(s.info["arrows"]) == (arrow == "yes")
            sides.add(side)
            frames.add(frame)
            arrows.add(arrow)
    assert sides == {"above", "below"} and frames == arrows == {"yes", "no"}
    assert backgrounds == {"#ffffff", "#f7f7f7"}  # the plain and printout looks, and the report look


@contextlib.contextmanager
def _block(fontsize):
    """Register a block at the top of the axes before item 101 chooses its side."""
    def place(scene, fig, axes):
        text = axes["main"].annotate("█", xy=(0.5, 1), xycoords="axes fraction", ha="center", va="top", fontsize=fontsize)
        scene.texts.add("other", text)

    def apply(scene, m):
        scene.on("draw_axes", place)

    block = Mutator(9352, "test-block", "draw", {}, apply, order=100)
    cfg = cfg_with()
    MUTATORS[block.key] = block
    try:
        yield cfg.update({"mutators": {block.key: {"on": True, "p": 1}}})
    finally:
        MUTATORS.pop(block.key)


def test_the_side_less_drawn_and_room_made():
    cfg = cfg_with(["curve-count"]).set("curve-count", count=[3, 3])
    grown = 0
    for seed in range(10):
        s = make_plot(cfg, seed)
        v = s.runs[KEY].values
        assert v["drawn_cells"][0] >= 0
        lim = s.spec.limits["y"]
        grown += tuple(lim.margins) != (0.05, 0.05)
    assert grown  # the axes grew to make room
    for seed in range(6):  # one curve: nothing else is drawn over the piece; the side that needs less room
        s = make_plot(cfg_with(), seed)
        assert s.runs[KEY].values["drawn_cells"] == [0]
    with _block(46) as cfg:  # confined to the upper half, leaving room below
        sides = [make_plot(cfg, seed).runs[KEY].values["side"][0] for seed in range(8)]
    assert sides == ["below"] * 8  # a text counts as drawn
    with _block(150) as cfg:  # extends past the middle and even the lower fragment would erase part of the glyph
        for seed in range(8):
            with pytest.raises(PlotFailed, match="zoom-fragment: panel 0 hides '█' at "):
                make_plot(cfg, seed)


def test_a_coarse_recording():
    cfg = cfg_with(["record-step", "event-number"], arrow=["yes"]).set("record-step", step=[0.3, 0.5])
    drawn = 0
    for seed in range(40):
        s = make_plot(cfg.set("event-number", count=[1, 3]), seed)
        drawn += s.runs[KEY].values.get("side", [None])[0] is not None
    assert drawn > 30


def test_no_rows_and_covered_points_flagged():
    cols = columns(MUTATORS)
    more = ["event-number", "curve-count"]
    covered = uncovered = 0
    for seed in range(20, 28):  # with 3 or 4 curves the piece stands over points of other curves on some plots
        cfg = cfg_with(more).set("event-number", count=[2, 4]).set("curve-count", count=[3, 4]).set("base", noise="low")
        s = make_plot(cfg, seed)
        b = make_plot(load().only(more).set("event-number", count=[2, 4]).set("curve-count", count=[3, 4])
                      .set("base", noise="low"), seed)
        got, want = rows(s, "x.png", cols), rows(b, "x.png", cols)
        assert [{k: r[k] for k in KEPT} for r in got] == [{k: r[k] for k in KEPT} for r in want]
        assert s.geometry["axes"][KEY]["rows"] is False
        W, H = s.geometry["size"]
        x0, y0, w, h = s.geometry["axes"][KEY]["pos"]
        left, top, right, bottom = x0 * W, H - (y0 + h) * H, (x0 + w) * W, H - y0 * H
        a = ink(Image.open(io.BytesIO(s.output)))
        for r in got:
            for k in ("peak", "tg"):
                if r[f"{k}_x"] is None:
                    continue
                x, y = r[f"{k}_x"], r[f"{k}_y"]
                under = left <= x <= right and top <= y <= bottom
                assert r[f"{k}_covered"] == int(under) or min(abs(x - left), abs(x - right), abs(y - top),
                                                               abs(y - bottom)) < 2
                if under:
                    covered += 1
                elif r[f"{k}_covered"] == 0:
                    uncovered += 1
                    assert a[int(y) - 2:int(y) + 3, int(x) - 2:int(x) + 3].max() > 0.5, (seed, k)  # on ink
                # the pixel follows the axes' limits as drawn
                f = {q: float(r[q]) for q in ("box_tl_x", "box_tr_x", "box_tl_y", "box_bl_y", "ylim0", "ylim1",
                                               "event_y")}
                want_y = f["box_bl_y"] - (f["event_y"] - f["ylim0"]) / (f["ylim1"] - f["ylim0"]) * (
                    f["box_bl_y"] - f["box_tl_y"])
                assert y == pytest.approx(want_y, abs=1e-6)
    assert covered and uncovered


def test_explicit_limits_on_both_sides_leave_no_room():
    def fix(scene, m):
        scene.spec.limits["y"].limits = (-1e-3, 1e-3)
    fixed = Mutator(9353, "test-fixed-limits", "draw", {}, fix, order=100)  # before item 101 in the draw stage
    cfg = cfg_with()
    saved = MUTATORS.get(fixed.key)
    MUTATORS[fixed.key] = fixed
    try:
        cfg = cfg.update({"mutators": {fixed.key: {"on": True, "p": 1}}})
        with pytest.raises(PlotFailed, match="no room"):
            make_plot(cfg, 1)
    finally:
        if saved is None:
            MUTATORS.pop(fixed.key)
        else:
            MUTATORS[fixed.key] = saved


def test_limits():
    for name, bad in (("magnification", 1), ("magnification", [0.5, 2]), ("length", 1), ("frame", ["dashed"]),
                      ("arrow", [True])):
        with pytest.raises(ConfigError):
            cfg_with(**{name: bad})
    cfg_with(magnification=[1.001, 20], length=[1.001, 20], frame="no", arrow="yes")


def test_other_draws_stay():
    with with_test_mutators() as cfg:
        for seed in range(5):
            a = make_plot(cfg.only(["test-float"]), seed)
            b = make_plot(cfg.only(["test-float", KEY]), seed)
            assert a.runs["test-float"].values == b.runs["test-float"].values
            assert np.array_equal(a.curves[0].noisy, b.curves[0].noisy) and a.knobs == b.knobs


MINE = ["return-loop", "calculated-curve", "second-quantity", "zoom-panel", "inset", "inset-other", "zoom-fragment"]


def test_items_28_29_34_77_98_99_101_together(tmp_path):
    keys = [k for k in MINE if k in MUTATORS] + ["event-number", "curve-count"]
    cfg = load().only(keys).set("event-number", count=[1, 3]).set("curve-count", count=[1, 3]).set("base", noise="low")
    out = generate(cfg, 12, 1200, tmp_path / "set")
    records = list(map(json.loads, open(out / "plots.jsonl", encoding="utf-8")))
    failed = list(csv.DictReader(open(out / "failed.csv", encoding="utf-8")))
    labels = list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))
    assert len(records) + len(failed) == 12 and len(failed) <= 1
    for rec in records:
        mine = [r for r in labels if int(r["seed"]) == rec["seed"]]
        assert len(mine) == sum(c["n_events"] + sum(b["n_events"] for b in c["branches"]) for c in rec["curves"])
        a = ink(Image.open(out / rec["path"]))
        for r in mine:
            for k in ("peak", "tg"):
                if r[f"{k}_x"] and r[f"{k}_covered"] == "0" and r[f"{k}_inside_box"] == "True":
                    x, y = float(r[f"{k}_x"]), float(r[f"{k}_y"])
                    assert a[int(y) - 2:int(y) + 3, int(x) - 2:int(x) + 3].max() > 0.5, (rec["seed"], k)
