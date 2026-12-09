"""Item 153, stretch."""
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
    return load().only(["stretch"]).set("stretch", **settings)


def frame_and_title(png):
    """From the image alone: the distance between the two vertical sides of the axes frame (the darkest columns in the
    left and right halves, as centroids over seven columns) and the width of the title's ink."""
    g = grey(png)
    col = (255 - g).sum(axis=0)
    half = len(col) // 2
    edges = []
    for lo, hi in ((0, half), (half, len(col))):
        i = lo + int(np.argmax(col[lo:hi]))
        idx = np.arange(i - 3, i + 4)
        edges.append(float((col[idx] * (idx + 0.5)).sum() / col[idx].sum()))
    top = int(0.05 * g.shape[0])  # the title lies in the top rows, above the frame
    cols = np.flatnonzero((g[:top] < 128).any(axis=0))
    return edges[1] - edges[0], cols.max() - cols.min()


def test_the_factor_is_measured_on_the_image():
    base = make_plot(load(), 4)
    frame0, title0 = frame_and_title(base.output)
    for f in (0.5, 0.65, 1.0, 1.4, 2.0):
        s = make_plot(cfg_with(factor=f), 4)
        assert s.runs["stretch"].values["factor"] == [f]
        frame, title = frame_and_title(s.output)
        assert frame / frame0 == pytest.approx(f, abs=0.01)
        assert title / title0 == pytest.approx(f, abs=0.03)   # the letters are stretched with the picture


def test_the_width_is_multiplied_and_the_height_kept():
    for seed, f in enumerate((0.3, 0.8, 1.7)):
        base = make_plot(load(), seed)
        w, h = base.image.size
        s = make_plot(cfg_with(factor=f), seed)
        assert s.image.size == (round(w * f), h) == Image.open(io.BytesIO(s.output)).size
        assert np.allclose(s.image.xy, base.image.xy * (s.image.size[0] / w, 1.0))


def test_one_is_the_base_picture():
    base = make_plot(load(), 2)
    s = make_plot(cfg_with(factor=1), 2)
    assert s.image.size == base.image.size and np.abs(grey(s.output) - grey(base.output)).max() <= 1


def test_recorded_pixels_stay_on_their_markers():
    assert max(marker_errors("stretch", range(4), scale=(0.65, 1.0), factor=0.65)) < 1.0
    assert max(marker_errors("stretch", range(4), scale=(1.4, 1.0), factor=1.4)) < 1.0


def test_labels(tmp_path):
    rows = check_labels(generate(cfg_with(factor=[0.65, 1.4]), 6, 60, tmp_path / "set"), 6)
    assert {int(r["img_H"]) for r in rows} == {int(r["H"]) for r in rows}


def test_limits():
    for bad in ({"factor": [0, 1]}, {"factor": [-1, 1]}, {"factor": [2, 1]}):
        with pytest.raises(ConfigError):
            cfg_with(**bad)
    cfg_with(factor=[0.01, 3])
