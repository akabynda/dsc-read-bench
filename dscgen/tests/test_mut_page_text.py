"""Item 157, page-text."""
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

from dscgen.mutators.page_text import COLUMN_SHARE, SENTENCES

VOCABULARY = {w for s in SENTENCES for w in s.split()}


def cfg_with(**settings):
    return load().only(["page-text"]).set("page-text", **settings)


def layout(base_size, s):
    """What the mutator drew, from its record: the order its sides were set in, the text type size and line step, and
    the geometry of the image: (edges in order, the texts by edge, the plot's offset in the image, the image size)."""
    w0, h0 = base_size
    size = max(8, round(0.03 * h0))
    step = round(1.25 * size)
    v = s.runs["page-text"].values
    order = [e for e in ("left", "right", "top", "bottom") if e in v["edges"][0]]
    texts = dict(zip(order, v["text"]))
    col = round(COLUMN_SHARE * w0)
    height = {e: len(texts[e]) * step + size for e in ("top", "bottom") if e in texts}
    dx, dy = col * ("left" in texts), height.get("top", 0)
    return order, texts, (dx, dy), (w0 + col * (("left" in texts) + ("right" in texts)),
                                    h0 + height.get("top", 0) + height.get("bottom", 0)), size, step, col


def test_sides_lines_and_the_growth_of_the_image():
    seen = set()
    for seed in range(12):
        base = make_plot(load(), seed)
        s = make_plot(cfg_with(sides=[1, 4], lines=[2, 6]), seed)
        order, texts, (dx, dy), size, *_ = layout(base.image.size, s)
        assert 1 <= len(order) <= 4 and s.image.size == size == Image.open(io.BytesIO(s.output)).size
        assert all(len(t) == s.runs["page-text"].values["lines"][0] for t in texts.values())
        seen.add(len(order))
        a = np.asarray(Image.open(io.BytesIO(s.output)).convert("RGBA"))
        w, h = base.image.size
        assert np.array_equal(a[dy:dy + h, dx:dx + w], np.asarray(Image.open(io.BytesIO(base.output)).convert("RGBA")))
        assert np.allclose(s.image.xy, base.image.xy + (dx, dy))
    assert seen == {1, 2, 3, 4}


def test_text_is_plain_english_from_the_fixed_sentences():
    s = make_plot(cfg_with(sides=4, lines=8, cut=["whole"]), 3)
    for edge, lines in zip(("left", "right", "top", "bottom"), s.runs["page-text"].values["text"]):
        assert len(lines) == 8 and all(set(line.split()) <= VOCABULARY for line in lines)
    assert len(s.runs["page-text"].values["edges"][0]) == 4


def test_whole_lines_end_inside_the_picture_and_cut_lines_run_off_its_edge():
    for seed in range(4):
        base = make_plot(load(), seed)
        w0, h0 = base.image.size
        whole = make_plot(cfg_with(sides=[4, 4], lines=5, cut=["whole"]), seed)
        cut = make_plot(cfg_with(sides=[4, 4], lines=5, cut=["cut"]), seed)
        for s, runs_off in ((whole, False), (cut, True)):
            order, texts, (dx, dy), (W, H), size, step, col = layout(base.image.size, s)
            g = grey(s.output)
            top_strip, right_column = g[:dy], g[:, W - col:]
            assert ((top_strip[:, -3:] < 128).sum() > 4) == runs_off          # ink on the last columns of a strip
            assert ((right_column[:, -3:] < 128).sum() > 4) == runs_off       # and of the right column
            if not runs_off:
                assert (top_strip[:, -6:] > 128).all() and (right_column[:, -6:] > 128).all()
        assert cut.runs["page-text"].values["cut"] == ["cut"]


def test_the_lines_are_counted_on_the_image():
    for seed, n in enumerate((2, 4, 7)):
        base = make_plot(load(), seed)
        s = make_plot(cfg_with(sides=1, lines=n), seed)
        order, texts, (dx, dy), (W, H), size, step, col = layout(base.image.size, s)
        g = grey(s.output)
        (edge,) = order
        region = {"left": g[:, :col], "right": g[:, W - col:], "top": g[:dy], "bottom": g[H - (len(texts[edge]) * step + size):]}[edge]
        top = round(0.5 * size)
        slots = [(region[top + i * step - 2:top + (i + 1) * step - 2] < 128).sum() for i in range(n + 2)]
        n_set = len(texts[edge])
        assert n_set == n and all(v > 20 for v in slots[:n_set])
        if edge in ("top", "bottom"):
            assert not any(v > 20 for v in slots[n_set:])  # a strip holds just its lines
        else:
            assert (region[top + n_set * step + size:] > 128).all() or n_set * step + size >= H  # a column ends there


def test_recorded_pixels_stay_on_their_markers():
    assert max(marker_errors("page-text", range(5), sides=[1, 4], lines=[2, 6])) < 1.0


def test_labels(tmp_path):
    rows = check_labels(generate(cfg_with(sides=[1, 4], lines=[2, 6]), 8, 20, tmp_path / "set"), 8)
    assert all(int(r["img_W"]) >= int(r["W"]) and int(r["img_H"]) >= int(r["H"]) for r in rows)


def test_limits():
    for bad in ({"sides": [0, 2]}, {"sides": [1, 5]}, {"lines": [0, 3]}, {"cut": ["half"]}, {"sides": [3, 1]}):
        with pytest.raises(ConfigError):
            cfg_with(**bad)
