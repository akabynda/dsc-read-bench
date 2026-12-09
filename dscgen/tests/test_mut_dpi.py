"""Item 151, dpi."""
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
    return load().only(["dpi"]).set("dpi", **settings)


def sharpness(png_bytes):
    """Mean absolute difference of neighbouring pixels in a row, per pixel of the image's own size."""
    g = grey(png_bytes)
    return float(np.abs(np.diff(g, axis=1)).mean())


def test_small_is_the_base_divided_by_the_factor():
    for seed, n in enumerate((1.5, 2.2, 3.0, 4.0)):
        base = make_plot(load(), seed)
        w, h = base.image.size
        s = make_plot(cfg_with(factor=n, size=["small"]), seed)
        small = Image.open(io.BytesIO(s.output))
        assert s.runs["dpi"].values["factor"] == [n] and small.size == s.image.size
        assert small.size == (round(w / n), round(h / n))
        assert abs(w / small.size[0] - n) < n / small.size[0] + 1e-9  # the factor measured on the image
        assert np.allclose(s.image.xy, base.image.xy * (small.size[0] / w, small.size[1] / h))


def test_restored_has_the_old_size_and_has_lost_sharpness():
    for seed in range(3):
        base = make_plot(load(), seed)
        sharp = {1: sharpness(base.output)}
        for n in (1.5, 4.0):
            s = make_plot(cfg_with(factor=n, size=["restored"]), seed)
            assert s.image.size == base.image.size and np.allclose(s.image.xy, base.image.xy, atol=1e-9)
            sharp[n] = sharpness(s.output)
        assert sharp[1] > sharp[1.5] > sharp[4.0] and sharp[4.0] < 0.6 * sharp[1]


def test_small_keeps_the_ink_the_picture_had():
    base = make_plot(load(), 3)
    s = make_plot(cfg_with(factor=3, size=["small"]), 3)
    ink = lambda png: (255 - grey(png)).mean()
    assert ink(s.output) == pytest.approx(ink(base.output), rel=0.1)  # averaging keeps the mean darkness


def test_both_sizes_are_drawn():
    sizes = {make_plot(cfg_with(), seed).runs["dpi"].values["size"][0] for seed in range(20)}
    assert sizes == {"restored", "small"}


def test_recorded_pixels_stay_on_their_markers():
    assert max(marker_errors("dpi", range(4), scale=(1 / 3, 1 / 3), factor=3, size=["small"])) < 1.0
    assert max(marker_errors("dpi", range(4), factor=[1.5, 4], size=["restored"])) < 1.0


def test_labels(tmp_path):
    out = generate(cfg_with(factor=3, size=["small"]), 5, 30, tmp_path / "set")
    rows = check_labels(out, 5)
    assert all(int(r["img_W"]) < int(r["W"]) / 2.9 for r in rows)


def test_limits():
    for bad in ({"factor": [1, 2]}, {"factor": [0.5, 2]}, {"factor": [3, 2]}, {"size": ["big"]}):
        with pytest.raises(ConfigError):
            cfg_with(**bad)
    cfg_with(factor=[1.001, 20])
