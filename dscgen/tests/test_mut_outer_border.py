"""Item 138, outer-border."""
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

from dscgen.mutators.outer_border import COLORS


def cfg_with(**settings):
    return load().only(["outer-border"]).set("outer-border", **settings)


def test_frame_width_color_and_gap_are_measured_on_the_image():
    for seed, (pt, color, gap) in enumerate([(0.5, "black", 0.0), (2.0, "red", 0.02), (3.0, "blue", 0.05),
                                             (1.0, "gray", 0.01)]):
        base = make_plot(load(), seed)
        w, h = base.image.size
        s = make_plot(cfg_with(width=pt, color=[color], margin=gap), seed)
        lw = max(1, round(pt * 150 / 72))
        gx, gy = round(gap * w), round(gap * h)
        assert s.image.size == (w + 2 * (gx + lw), h + 2 * (gy + lw))
        a = np.asarray(Image.open(io.BytesIO(s.output)).convert("RGB"))
        want = np.array(COLORS[color])
        mid_y, mid_x = a.shape[0] // 2, a.shape[1] // 2
        # the frame is lw pixels of the color on every side, then white: count them from each edge
        for line in (a[mid_y, :], a[mid_y, ::-1], a[:, mid_x], a[::-1, mid_x]):
            run = 0
            while run < len(line) and np.array_equal(line[run], want):
                run += 1
            assert run == lw and tuple(line[lw]) == (255, 255, 255)
        # the plot's own pixels stay `gap` away from the inner edge of the frame
        b = np.asarray(Image.open(io.BytesIO(base.output)).convert("RGB"))
        assert np.array_equal(a[gy + lw:gy + lw + h, gx + lw:gx + lw + w], b)
        assert (a[lw:lw + gy, lw:-lw] == 255).all() and (a[lw:-lw, lw:lw + gx] == 255).all()


def test_width_and_color_are_drawn_apart():
    seen = set()
    for seed in range(40):
        v = make_plot(cfg_with(), seed).runs["outer-border"].values
        assert 0.5 <= v["width"][0] <= 3 and 0 <= v["margin"][0] <= 0.03
        seen.add(v["color"][0])
    assert seen == set(COLORS)
    pairs = {(round(make_plot(cfg_with(), seed).runs["outer-border"].values["width"][0], 1),
              make_plot(cfg_with(), seed).runs["outer-border"].values["color"][0]) for seed in range(10)}
    assert len({c for _, c in pairs}) > 1 and len({w for w, _ in pairs}) > 5


def test_points_move_with_the_plot_and_stay_on_their_markers():
    for seed in range(3):
        base = make_plot(load(), seed)
        s = make_plot(cfg_with(width=2, margin=0.03), seed)
        lw, gx, gy = round(2 * 150 / 72), round(0.03 * base.image.size[0]), round(0.03 * base.image.size[1])
        assert np.allclose(s.image.xy, base.image.xy + (gx + lw, gy + lw))
    assert max(marker_errors("outer-border", range(4), width=[1, 3], margin=[0, 0.05])) < 1.0


def test_labels(tmp_path):
    check_labels(generate(cfg_with(), 6, 70, tmp_path / "set"), 6)


def test_limits():
    for bad in ({"width": [0, 2]}, {"width": [-1, 2]}, {"margin": [0, 1]}, {"margin": [-0.1, 0.2]},
                {"color": ["green"]}, {"width": [3, 1]}):
        with pytest.raises(ConfigError):
            cfg_with(**bad)
    cfg_with(width=0.01, margin=[0, 0.99])
