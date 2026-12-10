"""Item 156, caption."""
import csv
import io

import numpy as np
import pytest
from PIL import Image

from dscgen import ConfigError, PlotFailed, generate, load, make_plot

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

import re

from dscgen.mutators.caption import TEMPLATES, break_lines


def cfg_with(words=None, **settings):
    cfg = load().only(["caption"]).set("caption", **settings)
    return cfg if words is None else cfg.update({"words": {"substances": words}})


def band_of(base_size, n):
    size = max(8, round(0.03 * base_size[1]))
    return round(n * round(1.25 * size) + size)


def text_rows(band, size, n_max=6):
    """The number of lines of text in a band under the picture, counted on the image: the slots where lines of the
    given type size are set (half a size from the top, one line step apart) that hold ink, if nothing lies below the
    last of them or above the first."""
    step, top = round(1.25 * size), round(0.5 * size)
    ink = [(band[top + i * step - 2:top + (i + 1) * step - 2] < 128).sum() for i in range(n_max)]
    n = sum(v > 20 for v in ink)
    assert all(v > 20 for v in ink[:n]) and not any(v > 20 for v in ink[n:])
    assert (band[:top - 2] >= 128).all()
    return n


def test_lines_are_broken_into_nearly_equal_lengths():
    assert break_lines("a bb ccc dddd", 1) == ["a bb ccc dddd"]
    assert break_lines("Figure 3. DSC thermogram of PET.", 2) == ["Figure 3. DSC", "thermogram of PET."]
    for text in ("Fig. 12. DSC curves of stearic acid and paraffin wax.", "Figure 2. DSC thermogram of epoxy resin."):
        for n in (1, 2, 3, 4):
            lines = break_lines(text, n)
            assert len(lines) == n and " ".join(lines) == text
            assert max(map(len, lines)) <= len(text) / n + 12
    assert break_lines("one two", 2) == ["one", "two"]


@pytest.mark.parametrize("text", [
    "Figure 1. DSC thermogram of PET.",
    "Fig. 12. DSC curves of stearic acid and paraffin wax.",
    "  αβ\tPET.\nrésine  ",
    "thermogram",
    "a b c",
])
def test_every_feasible_line_count_preserves_nonspace_characters(text):
    characters = "".join(text.split())
    for n in range(1, len(characters) + 1):
        lines = break_lines(text, n)
        assert len(lines) == n
        assert all(line.strip() for line in lines)
        assert "".join("".join(lines).split()) == characters
        if n <= len(text.split()):
            assert " ".join(lines) == " ".join(text.split())


@pytest.mark.parametrize("text,n", [("one two", 7), ("PET.", 1000000), (" \t\n", 1)])
def test_impossible_line_count_raises(text, n):
    with pytest.raises(PlotFailed, match="caption:.*nonspace characters"):
        break_lines(text, n)


@pytest.mark.parametrize("panels", [False, True])
def test_audit_ten_lines_are_visible_without_changing_the_plot(panels):
    seed = 1560000
    cfg = cfg_with(["PET"], template=[TEMPLATES[0]], number=[1, 1], lines=[10, 10])
    if panels:
        cfg = cfg.only(["caption", "panels"]).set("panels", rows=2, cols=2)
    base = make_plot(cfg.only(["panels"] if panels else []), seed)
    s = make_plot(cfg, seed)
    if panels:
        assert s.grid == (2, 2) and len(s.panels) == 4
    lines = s.runs["caption"].values["text"][0]
    assert s.runs["caption"].values["lines"] == [10]
    assert len(lines) == 10 and all(line.strip() for line in lines)
    assert "".join("".join(lines).split()) == "Figure1.DSCthermogramofPET."
    w, h = base.image.size
    assert s.image.size == (w, h + band_of((w, h), 10))
    assert np.array_equal(s.image.xy, base.image.xy)
    original, rendered = grey(base.output), grey(s.output)
    assert np.array_equal(rendered[:h], original)
    band = rendered[h:]
    ink_rows = np.flatnonzero((band < 128).any(axis=1))
    assert 1 + np.count_nonzero(np.diff(ink_rows) > 1) == 10
    assert text_rows(band, s.runs["caption"].values["font_size"][0], n_max=11) == 10


@pytest.mark.parametrize("n", [28, 1000000])
def test_impossible_caption_fails_the_plot(n):
    cfg = cfg_with(["PET"], template=[TEMPLATES[0]], number=[1, 1], lines=[n, n])
    with pytest.raises(PlotFailed, match="caption:.*nonspace characters"):
        make_plot(cfg, 1560000)


def test_the_text_follows_the_template_with_drawn_number_and_substances():
    words = ["PET", "indium", "stearic acid", "epoxy resin"]
    seen = set()
    for seed in range(30):
        s = make_plot(cfg_with(words, number=[1, 9], lines=[1, 1]), seed)
        (text,) = s.runs["caption"].values["text"][0]
        if text.startswith("Figure"):
            n, sub = re.fullmatch(r"Figure (\d+)\. DSC thermogram of (.+)\.", text).groups()
            subs = [sub]
        else:
            n, a, b = re.fullmatch(r"Fig\. (\d+)\. DSC curves of (.+) and (.+)\.", text).groups()
            subs = [a, b]
            assert a != b  # different substances
        assert 1 <= int(n) <= 9 and set(subs) <= set(words)
        assert s.runs["caption"].values["number"] == [int(n)]
        seen.add(text.split()[0])
    assert seen == {"Figure", "Fig."}


def test_the_band_holds_the_lines_and_the_plot_is_untouched():
    for seed, n in enumerate((1, 2, 3)):
        base = make_plot(load(), seed)
        w, h = base.image.size
        s = make_plot(cfg_with(lines=n, template=[TEMPLATES[1]]), seed)
        band = band_of((w, h), n)
        assert s.image.size == (w, h + band) == Image.open(io.BytesIO(s.output)).size
        assert np.array_equal(s.image.xy, base.image.xy)
        a = np.asarray(Image.open(io.BytesIO(s.output)).convert("RGBA"))
        assert np.array_equal(a[:h], np.asarray(Image.open(io.BytesIO(base.output)).convert("RGBA")))
        g = grey(s.output)[h:]
        assert (g < 128).sum() > 100 and text_rows(g, max(8, round(0.03 * h))) == n    # n lines of text measured on the image
        assert len(s.runs["caption"].values["text"][0]) == n


def test_the_dictionary_comes_from_the_config():
    for seed in range(6):
        s = make_plot(cfg_with(["alpha", "beta"], template=[TEMPLATES[1]]), seed)
        text = " ".join(s.runs["caption"].values["text"][0])
        assert set(s.runs["caption"].values["substances"][0]) == {"alpha", "beta"}
        assert "alpha" in text and "beta" in text


def test_caption_comes_before_the_margins():
    base = make_plot(load(), 1)
    w, h = base.image.size
    cfg = load().only(["caption", "page-margins"]).set("caption", lines=2).set("page-margins", margin=0.1)
    s = make_plot(cfg, 1)
    h_cap = h + band_of((w, h), 2)
    assert s.image.size == (w + 2 * round(0.1 * w), h_cap + 2 * round(0.1 * h_cap))  # the margin counts the caption
    a = grey(s.output)
    my = round(0.1 * h_cap)
    assert text_rows(a[my + h:my + h_cap, round(0.1 * w):round(0.1 * w) + w], max(8, round(0.03 * h))) == 2   # the caption is inside the margins


def test_recorded_pixels_stay_on_their_markers():
    assert max(marker_errors("caption", range(4), lines=[1, 2])) < 1.0


def test_labels(tmp_path):
    rows = check_labels(generate(cfg_with(lines=[1, 2]), 6, 80, tmp_path / "set"), 6)
    assert all(int(r["img_H"]) > int(r["H"]) and int(r["img_W"]) == int(r["W"]) for r in rows)


def test_limits():
    for bad in ({"number": [0, 3]}, {"lines": [0, 2]}, {"template": ["Figure"]}, {"lines": [2, 1]}):
        with pytest.raises(ConfigError):
            cfg_with(**bad)
    with pytest.raises(ConfigError):
        cfg_with(["PET", "PET"])
