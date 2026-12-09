"""Item 163, specks, and the image steps of the wave together."""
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

from scipy import ndimage

from dscgen import MUTATORS, PlotFailed
from dscgen.mutator import IMAGE_STEPS

IMAGE_KEYS = ["caption", "page-text", "neighbour", "footer", "outer-border", "page-margins", "rotation", "stretch",
              "dpi", "two-color", "specks"]


def cfg_with(**settings):
    return load().only(["specks"]).set("specks", **settings)


def specks_found(s, base):
    """The specks on the image, from the pixels alone: the connected groups of pixels that differ from the base picture
    (each speck is black or dark grey, a speck on ink changes nothing): their pixel boxes (height, width) and centers."""
    a = np.asarray(Image.open(io.BytesIO(s.output)).convert("RGB"), int)
    b = np.asarray(Image.open(io.BytesIO(base.output)).convert("RGB"), int)
    changed = (a != b).any(axis=2)
    labels, n = ndimage.label(changed)
    boxes = ndimage.find_objects(labels)
    dark = a.mean(axis=2)[changed]
    return [(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start, (sl[1].start + sl[1].stop) / 2,
             (sl[0].start + sl[0].stop) / 2) for sl in boxes], dark


def test_count_size_and_darkness_are_measured_on_the_image():
    for seed, (count, size) in enumerate(((30, 1), (30, 2), (30, 3), (30, 5), (60, 4))):
        base = make_plot(load(), seed)
        s = make_plot(cfg_with(count=count, size=size), seed)
        assert s.runs["specks"].values["count"] == [count] and s.runs["specks"].values["size"] == [size]
        found, dark = specks_found(s, base)
        assert 0.8 * count <= len(found) <= count      # a few fall on ink or on each other
        assert dark.max() <= 80                         # dark: black to a dark grey
        assert np.median([h for h, _, _, _ in found]) == size and np.median([w for _, w, _, _ in found]) == size


def test_the_places_are_uniform_over_the_picture():
    xs, ys = [], []
    for seed in range(20):
        base = make_plot(load(), seed)
        found, _ = specks_found(make_plot(cfg_with(count=40, size=1), seed), base)
        w, h = base.image.size
        xs += [x / w for _, _, x, _ in found]
        ys += [y / h for _, _, _, y in found]
    assert len(xs) > 600
    for v in (xs, ys):
        assert np.mean(v) == pytest.approx(0.5, abs=0.03) and np.std(v) == pytest.approx(1 / np.sqrt(12), abs=0.03)


def test_the_number_and_size_are_drawn_from_their_intervals():
    seen = [make_plot(cfg_with(count=[5, 100], size=[1, 3]), seed).runs["specks"].values for seed in range(30)]
    assert all(5 <= v["count"][0] <= 100 and 1 <= v["size"][0] <= 3 for v in seen)
    assert len({v["size"][0] for v in seen}) == 3 and max(v["count"][0] for v in seen) > 60


def test_no_pixel_moves():
    for seed in range(4):
        base, s = make_plot(load(), seed), make_plot(cfg_with(count=20, size=2), seed)
        assert s.image.size == base.image.size and np.array_equal(s.image.xy, base.image.xy)
    assert max(marker_errors("specks", range(4), count=[20, 100], size=[1, 3])) < 1.0


def test_labels(tmp_path):
    check_labels(generate(cfg_with(count=[5, 50], size=[1, 3]), 6, 25, tmp_path / "set"), 6)


def test_limits():
    for bad in ({"count": [0, 5]}, {"size": [0, 3]}, {"count": [5, 2]}, {"size": [1.5, 2]}):
        with pytest.raises(ConfigError):
            cfg_with(**bad)


def test_image_mutators_run_in_the_order_of_the_steps():
    on = load().only(IMAGE_KEYS)
    order = [m.key for m in sorted((MUTATORS[k] for k in on.on_keys()), key=lambda m: m.run_order)]
    assert order == IMAGE_KEYS
    assert [MUTATORS[k].image_step for k in IMAGE_KEYS] == ["caption", "page text", "neighbour", "footer", "border",
                                                            "margins", "geometry", "geometry", "resolution",
                                                            "black-and-white", "specks"]
    assert [IMAGE_STEPS.index(MUTATORS[k].image_step) for k in IMAGE_KEYS] == sorted(
        IMAGE_STEPS.index(MUTATORS[k].image_step) for k in IMAGE_KEYS)


def test_each_step_sees_the_picture_the_steps_before_it_left():
    """Caption, neighbour, border, margins and stretch on: every one counts its share of the picture as the steps
    before it left it, so the final size follows from the numbers drawn."""
    cfg = (load().only(["caption", "neighbour", "outer-border", "page-margins", "stretch"])
           .set("caption", lines=1).set("neighbour", side=["right"], size=0.5, picture=["scheme"])
           .set("outer-border", width=1, margin=0.01).set("page-margins", margin=0.1).set("stretch", factor=1.5))
    for seed in range(3):
        w, h = make_plot(load(), seed).image.size
        size = max(8, round(0.03 * h))
        h1 = h + round(round(1.25 * size) + size)                               # caption
        w1 = w + round(0.5 * w)                                                 # neighbour, as wide as half the picture
        lw = round(1 * 150 / 72)
        w2, h2 = w1 + 2 * (round(0.01 * w1) + lw), h1 + 2 * (round(0.01 * h1) + lw)  # border
        w3, h3 = w2 + 2 * round(0.1 * w2), h2 + 2 * round(0.1 * h2)             # margins
        assert make_plot(cfg, seed).image.size == (round(w3 * 1.5), h3)         # stretch


def test_all_image_mutators_together_with_several_events_and_curves(tmp_path):
    cfg = (load().only(IMAGE_KEYS + ["event-number", "curve-count"])
           .set("event-number", count=[1, 3]).set("curve-count", count=[1, 3])
           .set("dpi", factor=[1.5, 2.5]).set("two-color", share=[0.85, 0.95]).set("page-margins", margin=[-0.04, 0.2])
           .set("rotation", angle=[0.5, 3]))
    made = on_ink = in_image = 0
    for seed in range(12):
        try:
            s = make_plot(cfg, seed)
        except PlotFailed:
            continue
        made += 1
        assert s.image.size == Image.open(io.BytesIO(s.output)).size
        g = grey(s.output)
        for name, (x, y) in zip(s.points["names"], s.image.xy):
            if name[0] in ("peak", "tg") and 3 <= x < s.image.size[0] - 3 and 3 <= y < s.image.size[1] - 3:
                in_image += 1
                on_ink += g[int(y) - 3:int(y) + 4, int(x) - 3:int(x) + 4].min() < 128   # black pixels near the point
    assert made >= 10 and in_image > 10 and on_ink >= 0.85 * in_image
    out = generate(cfg, 6, 200, tmp_path / "set")
    rows = list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))
    assert rows and all(Image.open(out / r["path"]).size == (int(r["img_W"]), int(r["img_H"])) for r in rows)
