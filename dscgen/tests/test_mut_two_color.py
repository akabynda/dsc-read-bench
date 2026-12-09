"""Item 162, two-color."""
import csv
import io

import numpy as np
import pytest
from PIL import Image

from dscgen import ConfigError, generate, load, make_plot

from .helpers import with_test_mutators

RADIUS = 22  # pixels: a marker (an ellipse of about 26 × 30 pixels) lies within this of its center


def marker_errors(key, seeds, scale=(1.0, 1.0), **settings):
    """Distances (pixels) between the centroid of each peak marker in the output image and the recorded pixel point. The
    markers are magenta ellipses that the `test-probe` mutator draws at the peak tops before the image stage; each
    plot has one melting event. `scale` is how much the image stage shrinks the markers."""
    errors = []
    with with_test_mutators() as cfg:
        cfg = cfg.set("base", event=["melting"]).only(["test-probe", "test-events", key])
        cfg = cfg.set("test-events", k=[1, 1]).set(key, **settings)
        for seed in seeds:
            s = make_plot(cfg, seed)
            a = np.asarray(Image.open(io.BytesIO(s.output)).convert("RGB"), float)
            magenta = np.clip(np.minimum(a[..., 0], a[..., 2]) - a[..., 1], 0, None)
            peaks = [xy for name, xy in zip(s.points["names"], s.image.xy) if name[0] == "peak"]
            assert len(peaks) == len(s.info["probes"]) == 1
            (x, y), = peaks
            rx, ry = int(RADIUS * scale[0]) + 3, int(RADIUS * scale[1]) + 3
            c, r = int(round(x)), int(round(y))
            r0, r1, c0, c1 = max(r - ry, 0), min(r + ry + 1, a.shape[0]), max(c - rx, 0), min(c + rx + 1, a.shape[1])
            win = magenta[r0:r1, c0:c1]
            assert win.sum() > 0, (key, seed, "no marker near the recorded point")
            rows, cols = np.mgrid[r0:r1, c0:c1]
            cx, cy = (win * (cols + 0.5)).sum() / win.sum(), (win * (rows + 0.5)).sum() / win.sum()
            errors.append(float(np.hypot(cx - x, cy - y)))
    return errors


def grey(png_bytes):
    return np.asarray(Image.open(io.BytesIO(png_bytes)).convert("L"), float)


def check_labels(out, n):
    """The label columns of a set match its files: img_W and img_H are the image's size, and each point's
    inside_image flag is what its pixel position says; the rows are those of the plots (one event each)."""
    rows = list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))
    assert len(rows) == n
    for r in rows:
        w, h = Image.open(out / r["path"]).size
        assert (int(r["img_W"]), int(r["img_H"])) == (w, h)
        for kind in ("peak", "tg", "box_tl", "box_tr", "box_br", "box_bl"):
            if r[f"{kind}_x"] == "":
                continue
            x, y = float(r[f"{kind}_x"]), float(r[f"{kind}_y"])
            assert (r[f"{kind}_inside_image"] == "True") == (0 <= x < w and 0 <= y < h), (r["seed"], kind)
    return rows

def cfg_with(**settings):
    return load().only(["two-color"]).set("two-color", **settings)


def level(hex_color):
    """Pillow's grey value of a color, by Pillow itself."""
    return Image.new("RGB", (1, 1), hex_color).convert("L").getpixel((0, 0))


def background(base):
    """The brightness of the plot's background, measured on the picture: the median grey inside the axes frame, where
    the background covers most of the pixels."""
    pts = dict(zip(base.points["names"], base.image.xy))
    (x0, y0), (x1, y1) = pts[("box_tl",)], pts[("box_br",)]
    return float(np.median(grey(base.output)[int(y0) + 3:int(y1) - 3, int(x0) + 3:int(x1) - 3]))


def expected(s, base, share):
    lightest = max(level(line.color or c.color) for c in s.curves for line in c.lines)
    return lightest + share * (background(base) - lightest)


def test_the_threshold_lies_at_the_drawn_share_between_the_lightest_curve_and_the_background():
    for seed, share in enumerate((0.1, 0.3, 0.5, 0.7, 0.9, 0.5, 0.2, 0.8)):
        base = make_plot(load(), seed)
        s = make_plot(cfg_with(share=share), seed)
        (thr,) = s.runs["two-color"].values["threshold"]
        assert s.runs["two-color"].values["share"] == [share]
        assert thr == pytest.approx(expected(s, base, share), abs=1.0)
        # measured on the image: every pixel at or below the threshold went black, every pixel above it white
        g0, g1 = grey(base.output), grey(s.output)
        assert set(np.unique(g1)) <= {0.0, 255.0}
        assert g0[g1 == 0].max() <= thr + 1e-9 < g0[g1 == 255].min() + 1e-9
        assert g0[g1 == 0].max() == pytest.approx(thr, abs=1.0)  # no gap between the levels: the threshold is tight


def test_several_curves_use_the_lightest():
    with_curves = load().only(["two-color", "curve-count"]).set("curve-count", count=[4, 4]).set("two-color", share=0.5)
    for seed in range(4):
        base = make_plot(load().only(["curve-count"]).set("curve-count", count=[4, 4]), seed)
        s = make_plot(with_curves, seed)
        assert len(s.curves) == 4
        assert s.runs["two-color"].values["threshold"][0] == pytest.approx(expected(s, base, 0.5), abs=1.0)
        colors = [level(c.color) for c in s.curves]
        assert min(colors) < max(colors) or len(set(c.color for c in s.curves)) == 1


def test_only_black_and_white_remain_and_nothing_moves():
    for seed in range(5):
        base = make_plot(load(), seed)
        s = make_plot(cfg_with(share=[0.2, 0.9]), seed)
        a = np.asarray(Image.open(io.BytesIO(s.output)))
        assert a.shape == np.asarray(Image.open(io.BytesIO(base.output))).shape
        assert set(np.unique(a[..., :3])) <= {0, 255} and (a[..., 0] == a[..., 1]).all() and (a[..., 3] == 255).all()
        assert s.image.size == base.image.size and np.array_equal(s.image.xy, base.image.xy)


def test_a_higher_share_blackens_more():
    black = [(grey(make_plot(cfg_with(share=sh), 2).output) == 0).mean() for sh in (0.1, 0.4, 0.7, 0.95)]
    assert all(a < b for a, b in zip(black, black[1:]))  # the grid and the antialiased edges go black near the background


def test_recorded_pixels_are_where_they_were():
    for seed in range(4):
        assert np.array_equal(make_plot(cfg_with(), seed).image.xy, make_plot(load(), seed).image.xy)


def test_labels(tmp_path):
    check_labels(generate(cfg_with(), 6, 15, tmp_path / "set"), 6)


def test_limits():
    for bad in ({"share": [0, 0.5]}, {"share": [0.5, 1]}, {"share": [-0.1, 0.5]}, {"share": [0.7, 0.3]}):
        with pytest.raises(ConfigError):
            cfg_with(**bad)
    cfg_with(share=[0.001, 0.999])
