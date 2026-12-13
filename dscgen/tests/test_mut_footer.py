"""Item 90, footer."""
import csv
import io

import numpy as np
import pytest
from PIL import Image, ImageFont

from dscgen import MUTATORS, ConfigError, generate, labels, load, make_plot, visibility, visibility_raster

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

from dscgen.mutators.footer import TEXTS, fill, strip


def cfg_with(**settings):
    return load().only(["footer"]).set("footer", **settings)


def thickness(base_size):
    return round(1.7 * max(6, round(0.02 * min(base_size))))


def test_each_edge_gets_a_strip_and_the_plot_is_untouched():
    for seed in range(6):
        base = make_plot(load(), seed)
        w, h = base.image.size
        t = thickness((w, h))
        s = make_plot(cfg_with(lines=[1, 3]), seed)
        edges = s.runs["footer"].values["edges"][0]
        assert len(edges) == len(set(edges)) and 1 <= len(edges) <= 3 and set(edges) <= {"left", "right", "bottom"}
        dx, dy = t * ("left" in edges), 0
        assert s.image.size == (w + t * (("left" in edges) + ("right" in edges)), h + t * ("bottom" in edges))
        a = np.asarray(Image.open(io.BytesIO(s.output)).convert("RGBA"))
        b = np.asarray(Image.open(io.BytesIO(base.output)).convert("RGBA"))
        assert np.all(a[..., 3] == 255)
        assert np.array_equal(a[dy:dy + h, dx:dx + w], b)
        assert np.allclose(s.image.xy, base.image.xy + (dx, dy))


def test_footer_preserves_numeric_targets():
    cfg = load()
    base = make_plot(cfg.only(()), 6686)
    printed = make_plot(cfg.only("footer"), 6686)
    assert printed.png == base.png
    columns = labels.columns(MUTATORS)
    before, = labels.rows(base, "base.png", columns)
    after, = labels.rows(printed, "printed.png", columns)
    assert before["image_route"] == after["image_route"] == "numeric"
    assert all(before[key] == after[key] for key in labels.MASK_COLUMNS)
    expected = visibility.available_targets(before)
    dx = thickness(base.image.size) if "left" in printed.runs["footer"].values["edges"][0] else 0
    for key in ("left", "right", "peak"):
        x, y = expected[key]
        expected[key] = (x + dx, y)
    assert visibility.available_targets(after) == expected


def test_footer_preserves_transparency_in_the_plot():
    image = Image.new("RGBA", (120, 80), "white")
    image.putpixel((20, 20), (23, 45, 67, 0))
    printed = strip(image, "bottom", 24, "Pyris", ImageFont.load_default(size=14), "left")
    assert printed.getpixel((20, 20)) == (23, 45, 67, 0)
    assert printed.getchannel("A").histogram()[255] == image.width * image.height - 1
    buf = io.BytesIO()
    printed.save(buf, "PNG")
    assert visibility_raster._rgb(buf.getvalue()) is None


def test_the_number_of_edges_is_drawn_and_limited_by_the_edges_allowed():
    counts = set()
    for seed in range(30):
        counts.add(len(make_plot(cfg_with(lines=[1, 3]), seed).runs["footer"].values["edges"][0]))
    assert counts == {1, 2, 3}
    for seed in range(5):
        edges = make_plot(cfg_with(lines=[3, 3], side=["left", "bottom"]), seed).runs["footer"].values["edges"][0]
        assert sorted(edges) == ["bottom", "left"]
        assert make_plot(cfg_with(lines=[1, 1], side=["right"]), seed).runs["footer"].values["edges"][0] == ["right"]


def test_the_line_runs_along_its_edge():
    for seed in range(8):
        base = make_plot(load(), seed)
        w, h = base.image.size
        t = thickness((w, h))
        s = make_plot(cfg_with(lines=[3, 3]), seed)
        a = grey(s.output)
        left, bottom = a[:, :t], a[h:, :]
        ys, xs = np.nonzero(left < 200)
        assert len(ys) > 30 and (ys.max() - ys.min()) > 1.8 * (xs.max() - xs.min() + 1)  # sideways: tall and narrow
        ys, xs = np.nonzero(bottom < 200)
        assert len(ys) > 30 and (xs.max() - xs.min()) > 1.8 * (ys.max() - ys.min() + 1)  # straight: wide and flat
        assert (xs.min() < 0.05 * a.shape[1]) or (xs.max() > 0.95 * a.shape[1])        # at a corner
        right = a[:, -t:]
        assert (right < 200).sum() > 30


def test_the_dots_are_filled_and_each_edge_has_a_line_of_the_item():
    for text in TEXTS:
        line = fill(text, np.random.default_rng(1))
        assert "…" not in line and (line == text or line.split()[0] in ("Downloaded", "Published", "©"))
    for seed in range(10):
        s = make_plot(cfg_with(lines=[3, 3]), seed)
        printed = s.runs["footer"].values["printed"]
        assert len(printed) == 3 and all("…" not in p for p in printed)


def test_recorded_pixels_stay_on_their_markers():
    assert max(marker_errors("footer", range(5), lines=[3, 3])) < 1.0


def test_labels(tmp_path):
    rows = check_labels(generate(cfg_with(lines=[1, 3]), 6, 90, tmp_path / "set"), 6)
    assert all(int(r["img_W"]) >= int(r["W"]) and int(r["img_H"]) >= int(r["H"]) for r in rows)


def test_limits():
    for bad in ({"lines": [0, 2]}, {"lines": [1, 4]}, {"lines": [3, 1]}, {"side": ["top"]}, {"text": ["Excel"]}):
        with pytest.raises(ConfigError):
            cfg_with(**bad)
