"""Curves on their own axes: a right axis, strips, panels. Rows name their axes and carry its limits and box."""
import csv
import io

import pytest
from PIL import Image

from dscgen import generate, make_plot

from .helpers import ink, with_test_mutators


def rows_of(out):
    return list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))


@pytest.mark.parametrize("mutator, other, panel", [("test-right-axis", "right", "0"), ("test-strips", "lower", "1")])
def test_rows_carry_their_axes(tmp_path, mutator, other, panel):
    with with_test_mutators() as cfg:
        cfg = cfg.only(["test-curves", mutator]).set("test-curves", k=[2, 2]).set("base", noise="low")
        out = generate(cfg, 4, 90, tmp_path / "set")
        plots = [make_plot(cfg, seed) for seed in range(90, 94)]
    rows = rows_of(out)
    for s in plots:
        g = s.geometry["axes"]
        assert g["main"]["panel"] == 0 and g[other]["panel"] == int(panel) and g[other]["rows"]
        mine = [r for r in rows if int(r["seed"]) == s.seed]
        for r in mine:
            axis = "main" if r["curve"] == "0" else other
            assert r["axis"] == axis and r["panel"] == ("0" if axis == "main" else panel)
            assert float(r["ylim0"]) == pytest.approx(g[axis]["ylim"][0]) and float(r["ylim1"]) == pytest.approx(
                g[axis]["ylim"][1])
            assert float(r["ax_bottom"]) == pytest.approx(g[axis]["pos"][1])
            kind = "tg" if r["tg_C"] else "peak"
            assert r[f"{kind}_inside_box"] == "True"  # inside the box of its own axes
            assert float(r["box_tl_y"]) < float(r["box_bl_y"])
        a = ink(Image.open(io.BytesIO(s.output)))
        for name, (x, y) in zip(s.points["names"], s.image.xy):
            if name[0] in ("peak", "tg"):
                assert a[int(y) - 2:int(y) + 3, int(x) - 2:int(x) + 3].max() > 0.5, (s.seed, name)
    if other == "lower":  # the lower strip's box is under the main one
        r0 = next(r for r in rows if r["curve"] == "0")
        r1 = next(r for r in rows if r["curve"] == "1" and r["seed"] == r0["seed"])
        assert float(r1["box_tl_y"]) > float(r0["box_bl_y"])


def test_main_axes_rows_are_unchanged():
    with with_test_mutators() as cfg:
        s = make_plot(cfg, 2)
    assert list(s.geometry["axes"]) == ["main"] and s.geometry["axes"]["main"]["rows"]
    from dscgen.labels import columns, rows
    from dscgen import MUTATORS
    (r,) = rows(s, "x.png", columns(MUTATORS))
    assert r["axis"] == "main" and r["panel"] == 0
    assert (r["xlim0"], r["ylim1"], r["ax_left"]) == (s.geometry["xlim"][0], s.geometry["ylim"][1], s.geometry["pos"][0])


def test_an_inset_has_no_rows_and_keeps_the_main_columns():
    from dscgen import MUTATORS
    from dscgen.labels import columns, final_points, rows
    with with_test_mutators() as cfg:
        cfg = cfg.set("base", noise="low")
        for seed in range(3):
            base, s = make_plot(cfg, seed), make_plot(cfg.only(["test-inset"]), seed)
            g = s.geometry["axes"]
            assert g["inset"]["rows"] is False and len(s.line_handles) == 2
            assert not any(len(n) == 2 and n[1] == "inset" for n in s.points["names"])  # no box of its own
            (r,) = rows(s, "x.png", columns(MUTATORS))
            (b,) = rows(base, "x.png", columns(MUTATORS))
            assert {k: r[k] for k in ("axis", "panel", "peak_C", "tg_C")} == {k: b[k] for k in
                                                                               ("axis", "panel", "peak_C", "tg_C")}
            pts = final_points(s)  # the box columns are this plot's main box, its limits the main axes'
            assert (r["box_tl_x"], r["box_br_y"]) == (pts[("box_tl",)][0], pts[("box_br",)][1])
            assert (r["xlim0"], r["ylim1"]) == (s.geometry["xlim"][0], s.geometry["ylim"][1])
            assert s.info["inset_ticks"] == {5.0}  # styles reach every axes
            assert "upper left" in s.texts.corners["inset"] and "upper left" not in s.spec.corners_taken


def test_the_legend_lists_curves_on_every_axes():
    with with_test_mutators() as cfg:
        cfg = cfg.only(["test-curves", "test-right-axis", "test-names"]).set("test-curves", k=[2, 2])
        cfg = cfg.set("test-names", place="legend")
        found = 0
        for seed in range(12):
            s = make_plot(cfg, seed)
            if not s.layout["legend"]:
                continue
            found += 1
            assert s.spec.lines[1].axes == "right"
            assert s.info["legend"] and [c.label for c in s.curves] == [c.name for c in s.curves]
            assert s.info["legend_texts"] == [c.name for c in s.curves]  # the right-axis curve too
            assert s.info["owners"] == [0, 1]
        assert found


def test_a_twin_axes_line_does_not_cross_the_legend():
    """The legend goes on the axes drawn last over the main box (the right axis), so a line of the right axis through
    the legend's corner is under the legend: no magenta pixel inside the legend box."""
    import numpy as np
    with with_test_mutators() as cfg:
        cfg = cfg.only(["test-curves", "test-right-axis", "test-twin-diagonals"]).set("test-curves", k=[2, 2])
        found = 0
        for seed in range(12):
            s = make_plot(cfg, seed)
            if not s.layout["legend"]:
                continue
            found += 1
            assert s.info["legend_on"] == "right"
            img = np.asarray(Image.open(io.BytesIO(s.output)).convert("RGB")).astype(int)
            H, W = img.shape[:2]
            (fx0, fy0), (fx1, fy1) = s.info["legend_box"]
            x0, x1, y0, y1 = int(fx0 * W) + 3, int(fx1 * W) - 3, int(H - fy1 * H) + 3, int(H - fy0 * H) - 3
            inside = img[y0:y1, x0:x1]
            magenta = (inside[..., 0] > 220) & (inside[..., 1] < 60) & (inside[..., 2] > 220)
            assert not magenta.any(), seed
            assert ((img[..., 0] > 220) & (img[..., 1] < 60) & (img[..., 2] > 220)).any()  # drawn elsewhere
        assert found
