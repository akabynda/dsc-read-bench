"""Item 154, page-margins."""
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
    return load().only(["page-margins"]).set("page-margins", **settings)


def test_each_side_has_its_own_margin_and_the_size_follows():
    for seed in range(6):
        base = make_plot(load(), seed)
        w, h = base.image.size
        s = make_plot(cfg_with(margin=[-0.3, 0.5]), seed)
        left, right, top, bottom = s.runs["page-margins"].values["margin"]
        assert len({left, right, top, bottom}) == 4 and all(-0.3 <= a <= 0.5 for a in (left, right, top, bottom))
        assert s.image.size == (w + round(left * w) + round(right * w), h + round(top * h) + round(bottom * h))
        assert s.image.size == Image.open(io.BytesIO(s.output)).size
        assert np.allclose(s.image.xy, base.image.xy + (round(left * w), round(top * h)))


def test_a_positive_margin_is_white_and_a_negative_one_cuts_a_strip():
    base = make_plot(load(), 4)
    w, h = base.image.size
    b = np.asarray(Image.open(io.BytesIO(base.output)).convert("RGBA"))
    s = make_plot(cfg_with(margin=0.2), 4)
    a = np.asarray(Image.open(io.BytesIO(s.output)).convert("RGBA"))
    mx, my = round(0.2 * w), round(0.2 * h)
    assert a.shape[:2] == (h + 2 * my, w + 2 * mx)
    assert np.array_equal(a[my:my + h, mx:mx + w], b) and (a[:my] == 255).all() and (a[:, :mx] == 255).all()
    assert (a[-my:] == 255).all() and (a[:, -mx:] == 255).all()
    s = make_plot(cfg_with(margin=-0.1), 4)
    a = np.asarray(Image.open(io.BytesIO(s.output)).convert("RGBA"))
    cx, cy = round(0.1 * w), round(0.1 * h)
    assert np.array_equal(a, b[cy:h - cy, cx:w - cx]) and a.shape[0] == h - 2 * cy
    assert 0.79 < a.shape[1] / w < 0.81  # (1 + a1 + a2) w


def test_cut_points_keep_their_rows_and_say_they_are_outside(tmp_path):
    n = 12
    base = list(csv.DictReader(open(generate(load(), n, 100, tmp_path / "base") / "labels.csv", encoding="utf-8")))
    out = generate(cfg_with(margin=-0.4), n, 100, tmp_path / "set")
    rows = check_labels(out, n)  # one row per plot still; the flags agree with the pixels
    inside = [(r["peak_inside_image"] or r["tg_inside_image"]) == "True" for r in rows]
    assert any(inside) and not all(inside)  # with the middle fifth left, some points are cut away and some are not
    for r, b in zip(rows, base):  # the truths are those of the base plot
        assert (r["seed"], r["onset_C"], r["peak_C"], r["dH"], r["tg_C"]) == (
            b["seed"], b["onset_C"], b["peak_C"], b["dH"], b["tg_C"])
        assert float(r["img_W"]) == pytest.approx(0.2 * float(b["W"]), abs=1.5)
        assert float(r["peak_x"] or r["tg_x"]) == pytest.approx(float(b["peak_x"] or b["tg_x"]) - 0.4 * float(b["W"]),
                                                                abs=1.0)
    assert any(r["box_tl_inside_image"] == "False" for r in rows)  # a corner of the axes box is cut away


def test_recorded_pixels_stay_on_their_markers():
    assert max(marker_errors("page-margins", range(4), margin=[0, 0.4])) < 1.0
    assert max(marker_errors("page-margins", range(4), margin=[-0.05, 0.05])) < 1.0


def test_limits():
    for bad in ({"margin": [-0.5, 0.1]}, {"margin": [-0.6, 0]}, {"margin": [0.3, 0.1]}):
        with pytest.raises(ConfigError):
            cfg_with(**bad)
    cfg_with(margin=[-0.49, 3])
