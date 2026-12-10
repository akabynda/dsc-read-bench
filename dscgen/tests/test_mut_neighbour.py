"""Item 108, neighbour."""
import csv
import io

import numpy as np
import pytest
from PIL import Image

from dscgen import ConfigError, PlotFailed, generate, load, make_plot
from dscgen.mutators import neighbour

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
from dscgen.mutators.neighbour import grain, scheme, spectrum_data


def cfg_with(**settings):
    return load().only(["neighbour"]).set("neighbour", **settings)


def neighbour_area(s, base_size, side):
    """The pixels of the output that lie in the added picture."""
    w, h = base_size
    img = np.asarray(Image.open(io.BytesIO(s.output)).convert("RGB"))
    W, H = s.image.size
    return {"left": img[:, :W - w], "right": img[:, w:], "top": img[:H - h], "bottom": img[h:]}[side]


@pytest.mark.parametrize("side", ["left", "right", "top", "bottom"])
def test_the_image_grows_by_the_picture_and_the_plot_moves_with_its_points(side):
    for seed in range(3):
        base = make_plot(load(), seed)
        (w, h), size = base.image.size, 0.5
        nw, nh = (round(size * w), h) if side in ("left", "right") else (w, round(size * h))
        s = make_plot(cfg_with(side=[side], size=size, picture=["scheme"]), seed)
        assert s.image.size == (w + (nw if nh == h else 0), h + (nh if nw == w else 0))
        img = Image.open(io.BytesIO(s.output))
        assert img.size == s.image.size
        shift = {"left": (nw, 0), "right": (0, 0), "top": (0, nh), "bottom": (0, 0)}[side]
        a, b = np.asarray(img.convert("RGBA")), np.asarray(Image.open(io.BytesIO(base.output)).convert("RGBA"))
        assert np.array_equal(a[shift[1]:shift[1] + h, shift[0]:shift[0] + w], b)  # the plot is untouched
        assert np.allclose(s.image.xy, base.image.xy + shift)


@pytest.mark.parametrize("side", ["left", "right", "top", "bottom"])
def test_recorded_pixels_stay_on_their_markers(side):
    assert max(marker_errors("neighbour", range(4), side=[side], size=[0.3, 0.8])) < 1.0


def test_the_size_is_a_share_of_the_plots_side():
    for size in (0.25, 0.9):
        base = make_plot(load(), 5).image.size
        s = make_plot(cfg_with(size=size, side=["right"]), 5)
        assert s.image.size == (base[0] + round(size * base[0]), base[1])
        s = make_plot(cfg_with(size=size, side=["top"]), 5)
        assert s.image.size == (base[0], base[1] + round(size * base[1]))


def test_the_grainy_field_is_grey_and_grainy():
    s = make_plot(cfg_with(picture=["grainy field"], side=["right"], size=0.6), 1)
    area = neighbour_area(s, make_plot(load(), 1).image.size, "right").astype(float)
    assert np.array_equal(area[..., 0], area[..., 1]) and np.array_equal(area[..., 1], area[..., 2])  # grey
    assert 120 < area[..., 0].mean() < 180 and area[..., 0].std() > 25
    assert grain(np.random.default_rng(0), 50, 40).size == (50, 40)


def test_the_spectrum_has_narrow_peaks_on_its_own_axes():
    for seed in range(5):
        x, y = spectrum_data(np.random.default_rng(seed))
        tops = np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]) & (y[1:-1] > 0.08)) + 1
        assert len(tops) >= 6
        for i in tops:  # full width at half height, from the line itself
            lo, hi = i, i
            while lo > 0 and y[lo - 1] > y[i] / 2:
                lo -= 1
            while hi < len(y) - 1 and y[hi + 1] > y[i] / 2:
                hi += 1
            assert (x[hi] - x[lo]) < 0.05 * (x[-1] - x[0])  # below 5 % of the axis
    s = make_plot(cfg_with(picture=["spectrum"], side=["left"], size=0.7), 2)
    area = neighbour_area(s, make_plot(load(), 2).image.size, "left").astype(float).mean(axis=2)
    assert (area < 100).mean() < 0.1 and (area < 100).sum() > 500 and (area > 240).mean() > 0.8  # black line on white


def test_the_scheme_is_boxes_and_arrows_on_white():
    s = make_plot(cfg_with(picture=["scheme"], side=["bottom"], size=0.7), 3)
    area = neighbour_area(s, make_plot(load(), 3).image.size, "bottom").astype(float).mean(axis=2)
    assert 0.005 < (area < 128).mean() < 0.15 and (area > 240).mean() > 0.85
    assert np.array_equal(np.unique(np.asarray(scheme(np.random.default_rng(1), 300, 200).convert("L")) > 128),
                          [False, True])


def test_the_picture_has_no_label_rows(tmp_path):
    cfg = cfg_with(side=["left", "top"], size=[0.4, 0.6])
    out = generate(cfg, 6, 40, tmp_path / "set")
    rows = check_labels(out, 6)  # one row per plot, as without the mutator
    base = list(csv.DictReader(open(generate(load(), 6, 40, tmp_path / "base") / "labels.csv", encoding="utf-8")))
    assert [r["event_number"] for r in rows] == [r["event_number"] for r in base]
    assert {r["W"] for r in rows} == {b["W"] for b in base}  # W and H stay the drawn plot's size; img_W and img_H grow
    assert all(int(r["img_W"]) > int(r["W"]) or int(r["img_H"]) > int(r["H"]) for r in rows)


def test_the_choices_are_drawn_and_recorded():
    seen = set()
    for seed in range(40):
        s = make_plot(cfg_with(), seed)
        v = s.runs["neighbour"].values
        assert 0.4 <= v["size"][0] <= 0.8
        seen.add((v["picture"][0], v["side"][0]))
    assert len({p for p, _ in seen}) == 3 and len({d for _, d in seen}) == 4


def test_limits():
    for bad in ({"size": [0, 0.5]}, {"size": [0.5, 1.2]}, {"size": [0.6, 0.4]}, {"side": ["middle"]},
                {"picture": ["photograph"]}):
        with pytest.raises(ConfigError):
            cfg_with(**bad)
    cfg_with(size=[0.01, 1.0])


@pytest.mark.parametrize("size", [(1350, 360), (720, 750), (150, 900), (900, 100), (120, 120)])
@pytest.mark.parametrize("seed", [1080000, 1080003, 5])
def test_spectrum_labels_and_ticks_fit_the_requested_raster(monkeypatch, size, seed):
    raster = neighbour._raster

    def checked_raster(fig, nw, nh):
        image = raster(fig, nw, nh)
        renderer = fig.canvas.get_renderer()
        ax, = fig.axes
        box = ax.get_tightbbox(renderer)
        assert 0 <= box.x0 < box.x1 <= nw
        assert 0 <= box.y0 < box.y1 <= nh
        assert ax.xaxis.label.get_text() == "2θ (°)"
        assert ax.yaxis.label.get_text() == "Intensity (a.u.)"
        assert image.size == size
        return image

    monkeypatch.setattr(neighbour, "_raster", checked_raster)
    neighbour.spectrum(np.random.default_rng(seed), *size)


@pytest.mark.parametrize("side", ["left", "right", "top", "bottom"])
@pytest.mark.parametrize("picture", ["scheme", "grainy field"])
def test_one_pixel_neighbour_keeps_requested_extent_and_point_geometry(side, picture):
    seed = 1080004
    base = make_plot(load(), seed)
    w, h = base.image.size
    # The audit's 0.001 share of 1200 pixels rounds to one; exercise both dimensions.
    size = 0.001 if side in ("left", "right") else 1 / h
    s = make_plot(cfg_with(side=[side], size=size, picture=[picture]), seed)
    expected = (w + 1, h) if side in ("left", "right") else (w, h + 1)
    assert s.image.size == expected
    assert s.runs["neighbour"].values["size"] == [size]
    shift = {"left": (1, 0), "right": (0, 0), "top": (0, 1), "bottom": (0, 0)}[side]
    original = np.asarray(Image.open(io.BytesIO(base.output)))
    result = np.asarray(Image.open(io.BytesIO(s.output)))
    assert np.array_equal(result[shift[1]:shift[1] + h, shift[0]:shift[0] + w], original)
    np.testing.assert_allclose(s.image.xy, base.image.xy + shift, atol=1e-10, rtol=0)


@pytest.mark.parametrize("side", ["left", "right", "top", "bottom"])
def test_zero_rounded_extent_fails_explicitly(side):
    with pytest.raises(PlotFailed, match="neighbour:.*rounds to zero"):
        make_plot(cfg_with(side=[side], size=1e-6, picture=["scheme"]), 1080004)


@pytest.mark.parametrize("size", [(1, 750), (1200, 1), (8, 8)])
def test_spectrum_too_small_for_its_labels_fails_explicitly(size):
    with pytest.raises(PlotFailed, match="neighbour:.*spectrum.*fit"):
        neighbour.spectrum(np.random.default_rng(1080004), *size)


@pytest.mark.parametrize("side", ["left", "bottom"])
def test_spectrum_beside_real_panels_preserves_plot_pixels_and_points(side):
    cfg = load().only(["panels"]).set("panels", rows=1, cols=2)
    base = make_plot(cfg, 1080005)
    s = make_plot(cfg.only(["panels", "neighbour"]).set(
        "neighbour", picture=["spectrum"], side=[side], size=0.6), 1080005)
    w, h = base.image.size
    extent = round(0.6 * (w if side == "left" else h))
    shift = (extent, 0) if side == "left" else (0, 0)
    assert s.image.size == ((w + extent, h) if side == "left" else (w, h + extent))
    original = np.asarray(Image.open(io.BytesIO(base.output)))
    result = np.asarray(Image.open(io.BytesIO(s.output)))
    assert np.array_equal(result[shift[1]:shift[1] + h, shift[0]:shift[0] + w], original)
    np.testing.assert_allclose(s.image.xy, base.image.xy + shift, atol=1e-10, rtol=0)
