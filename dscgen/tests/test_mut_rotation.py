"""Item 152, rotation."""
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
    return load().only(["rotation"]).set("rotation", **settings)


def measured_angle(s):
    """The rotation in degrees counterclockwise, from the image alone: the slope of the line the top of the axes frame
    draws, fitted to the pixels in a narrow band around the line between the two recorded top corners."""
    g = grey(s.output)
    pts = dict(zip(s.points["names"], s.image.xy))
    (x0, y0), (x1, y1) = pts[("box_tl",)], pts[("box_tr",)]
    xs = np.arange(int(x0) + 15, int(x1) - 15)
    ys = []
    for x in xs:
        lo = int(y0 + (y1 - y0) * (x - x0) / (x1 - x0)) - 7
        band = 255 - g[lo:lo + 15, x]
        ys.append((band * np.arange(lo, lo + 15)).sum() / band.sum() + 0.5)
    return float(-np.degrees(np.arctan(np.polyfit(xs, ys, 1)[0])))  # y points down: a rise to the right is ccw


def test_the_angle_is_measured_on_the_image():
    for seed, angle in enumerate((1.0, 3.0, 8.0, 20.0, 40.0)):
        s = make_plot(cfg_with(angle=angle), seed)
        sign = 1 if s.runs["rotation"].values["direction"] == ["counterclockwise"] else -1
        assert s.runs["rotation"].values["angle"] == [angle]
        assert measured_angle(s) == pytest.approx(sign * angle, abs=0.15)


def test_both_directions_are_drawn():
    seen = {make_plot(cfg_with(), seed).runs["rotation"].values["direction"][0] for seed in range(20)}
    assert seen == {"clockwise", "counterclockwise"}
    for seed in range(4):
        s = make_plot(cfg_with(angle=5), seed)
        want = 5 if s.runs["rotation"].values["direction"] == ["counterclockwise"] else -5
        assert measured_angle(s) == pytest.approx(want, abs=0.15)


def test_the_canvas_holds_the_whole_picture_with_white_corners():
    for seed, angle in enumerate((2.0, 15.0, 44.0)):
        base = make_plot(load(), seed)
        w, h = base.image.size
        s = make_plot(cfg_with(angle=angle), seed)
        t = np.radians(angle)
        assert s.image.size == (int(np.ceil(w * np.cos(t) + h * np.sin(t) - 1e-9)),
                                int(np.ceil(w * np.sin(t) + h * np.cos(t) - 1e-9)))
        a = grey(s.output)
        assert a[0, 0] == a[0, -1] == a[-1, 0] == a[-1, -1] == 255  # empty corners are white
        assert (255 - a).sum() == pytest.approx((255 - grey(base.output)).sum(), rel=0.03)  # nothing was cut away
        assert all(0 <= x < s.image.size[0] and 0 <= y < s.image.size[1] for x, y in s.image.xy)


def test_zero_degrees_is_the_base_picture():
    base = make_plot(load(), 3)
    s = make_plot(cfg_with(angle=0), 3)
    assert s.image.size == base.image.size
    assert np.abs(grey(s.output) - grey(base.output)).max() <= 1
    assert np.allclose(s.image.xy, base.image.xy, atol=1e-9)


def test_recorded_pixels_stay_on_their_markers():
    assert max(marker_errors("rotation", range(5), angle=[0.5, 5])) < 1.0
    assert max(marker_errors("rotation", range(3), angle=[20, 44])) < 1.0


def test_labels(tmp_path):
    out = generate(cfg_with(angle=[1, 10]), 6, 50, tmp_path / "set")
    rows = check_labels(out, 6)
    assert all(r[f"{k}_inside_image"] == "True" for r in rows for k in ("box_tl", "box_tr", "box_br", "box_bl"))


def test_limits():
    for bad in ({"angle": [0, 45]}, {"angle": [-1, 3]}, {"angle": [5, 2]}, {"angle": [0, 60]}):
        with pytest.raises(ConfigError):
            cfg_with(**bad)
    cfg_with(angle=[0, 44.999])
