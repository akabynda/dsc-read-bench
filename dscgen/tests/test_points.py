"""Event points and axes corners in pixels of the saved image land on what they mark."""
import csv
import io

import numpy as np
from PIL import Image

from dscgen import generate, load, make_plot

from .helpers import ink, with_test_mutators


def ink_near(a, x, y, r=2):
    """Largest ink within r pixels of the continuous point (x, y)."""
    c, w = int(np.floor(x)), int(np.floor(y))
    return a[max(w - r, 0):w + r + 1, max(c - r, 0):c + r + 1].max()


def check_scene(s):
    a = ink(Image.open(io.BytesIO(s.output)))
    pts = dict(zip(s.points["names"], s.image.xy))
    for corner in ("box_tl", "box_tr", "box_br", "box_bl"):
        assert ink_near(a, *pts[(corner,)], r=1) > 0.6, (s.seed, corner)
    n = 0
    for (kind, *where), (x, y) in pts.items():
        if kind in ("peak", "tg"):  # on the curve; with low noise the drawn line passes within 2 px
            assert ink_near(a, x, y) > 0.5, (s.seed, kind, where, x, y)
            n += 1
    return n


def test_peak_and_tg_pixels_are_on_the_drawn_line():
    cfg = load().set("base", noise="low")
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(30)) == 30


def test_points_on_plots_with_several_curves_and_events():
    with with_test_mutators() as cfg:
        cfg = cfg.set("base", noise="low").only(["test-curves", "test-events"])
        assert sum(check_scene(make_plot(cfg, seed)) for seed in range(8)) > 16


def test_pixels_on_a_figure_size_that_is_not_whole():
    """At 7.0066 × 4.5066 in and 150 dpi the canvas is 1050.99 × 675.99 px, truncated to 1050 × 675. Magenta
    ellipses drawn at the peak tops (plot units, as the core computes them) must be centered on the recorded pixels."""
    with with_test_mutators() as cfg:
        cfg = cfg.set("base", event=["melting", "crystallization"]).only(["test-probe", "test-events"])
        for seed in range(4):
            s = make_plot(cfg, seed)
            assert s.geometry["size"] == [1050, 675] and s.image.size == (1050, 675)
            a = np.asarray(Image.open(io.BytesIO(s.output)).convert("RGB"), float)
            magenta = np.clip(np.minimum(a[..., 0], a[..., 2]) - a[..., 1], 0, None)
            peaks = [xy for name, xy in zip(s.points["names"], s.image.xy) if name[0] == "peak"]
            assert len(peaks) == len(s.info["probes"]) > 0
            for (x, y), probe in zip(peaks, s.info["probes"]):
                assert np.allclose((x, y), probe, atol=1e-9)
                c, r = int(x), int(y)
                win = magenta[r - 25:r + 26, c - 25:c + 26]
                rows, cols = np.mgrid[r - 25:r + 26, c - 25:c + 26]
                cx, cy = (win * (cols + 0.5)).sum() / win.sum(), (win * (rows + 0.5)).sum() / win.sum()
                assert abs(cx - x) < 0.25 and abs(cy - y) < 0.25, (seed, cx - x, cy - y)


def test_pixels_follow_the_axes_limits(tmp_path):
    """Recomputed from the label columns alone: x from xlim and the box, y from ylim and the box."""
    out = generate(load(), 20, 1, tmp_path / "set")
    for r in csv.DictReader(open(out / "labels.csv", encoding="utf-8")):
        kind = "tg" if r["tg_C"] else "peak"
        keys = ("box_tl_x", "box_tr_x", "box_tl_y", "box_bl_y", "xlim0", "xlim1", "ylim0", "ylim1", "event_y",
                f"{kind}_C", f"{kind}_x", f"{kind}_y")
        f = {k: float(r[k]) for k in keys}
        left, right, top, bottom = f["box_tl_x"], f["box_tr_x"], f["box_tl_y"], f["box_bl_y"]
        x = f[f"{kind}_C"] + (273.15 if r["units"] == "K_Wg" else 0)
        want_x = left + (x - f["xlim0"]) / (f["xlim1"] - f["xlim0"]) * (right - left)
        want_y = bottom - (f["event_y"] - f["ylim0"]) / (f["ylim1"] - f["ylim0"]) * (bottom - top)
        assert abs(f[f"{kind}_x"] - want_x) < 1e-6 and abs(f[f"{kind}_y"] - want_y) < 1e-6


def test_covered_flags():
    """A point under a registered text, the legend or a corner text is covered; the image stage moves the covers with
    the points; base rows are not covered."""
    from dscgen import MUTATORS
    from dscgen.labels import columns, rows
    cols = columns(MUTATORS)
    with with_test_mutators() as cfg:
        events = cfg.set("base", event=["melting", "crystallization", "glass_transition"])
        for seed in range(4):
            base = rows(make_plot(events, seed), "x.png", cols)
            assert all(r[f"{k}_covered"] == (0 if r[f"{k}_x"] is not None else None)
                       for r in base for k in ("onset", "peak", "tg"))
            for on in (["test-cover"], ["test-cover", "test-rotate"]):  # rotated: the covers turn with the points
                s = make_plot(events.only(on), seed)
                kind, _, _ = s.info["covered"]
                (r,) = rows(s, "x.png", cols)
                assert r[f"{kind}_covered"] == 1, (on, seed)
        found = 0
        cfg = cfg.only(["test-curves", "test-corner-legend", "test-legend-on-event"]).set("test-curves", k=[4, 4])
        for seed in range(10):  # against the legend's and the corner texts' boxes measured on the figure
            s = make_plot(cfg, seed)
            if not s.layout["legend"]:
                continue
            W, H = s.image.size
            boxes = [s.info["legend_box"]] + s.info["corner_boxes"]
            for r in rows(s, "x.png", cols):
                for k in ("onset", "peak", "tg"):
                    if r[f"{k}_x"] is None:
                        continue
                    fx, fy = r[f"{k}_x"] / W, 1 - r[f"{k}_y"] / H
                    under = any(b[0] <= fx <= b[2] and b[1] <= fy <= b[3] for b in boxes)
                    assert r[f"{k}_covered"] == int(under), (seed, k)
                    found += (k, r["curve"], r["event_number"]) == s.info["under_legend"] and under
        assert found >= 3  # the point the legend is put on is covered
