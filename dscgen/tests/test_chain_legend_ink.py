"""Legend lines and markers must clear nearby text at layout and PNG resolution."""
from copy import copy
from io import BytesIO

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
from matplotlib.colors import to_rgba
from matplotlib.text import Text
from PIL import Image

from dscgen import load, make_plot


def _config(place):
    cfg = load().only(["name-place", "markers"]).set("name-place", place="legend")
    return cfg if place is None else cfg.set("legend-place", on=True, place=place)


def _check_ink(scene, legend, labels):
    fig = legend.figure
    original = fig.dpi
    canvas = FigureCanvasAgg(fig)
    try:
        for dpi in (original, scene.spec.dpi):
            fig.set_dpi(dpi)
            canvas.draw()  # Refresh the legend offsets and annotation transforms at this resolution.
            if dpi == scene.spec.dpi:
                with Image.open(BytesIO(scene.output)) as png:
                    assert np.array_equal(np.asarray(canvas.buffer_rgba()), np.asarray(png.convert("RGBA")))

            # Isolate all sample ink, including anything that extends beyond the legend frame.
            layer = RendererAgg(*fig.bbox.size, dpi)
            ink = np.zeros(np.asarray(layer.buffer_rgba()).shape[:2], dtype=bool)
            for sample in legend.legend_handles:
                layer.clear()
                sample.draw(layer)
                pixels = np.asarray(layer.buffer_rgba())[:, :, 3] > 0
                assert pixels.any()
                ink |= pixels
                if sample.get_marker() != "None":
                    # A thick sample stroke must leave part of the marker visible.
                    bare = copy(sample)
                    bare.set_marker("none")
                    layer.clear()
                    bare.draw(layer)
                    assert np.any(pixels & (np.asarray(layer.buffer_rgba())[:, :, 3] == 0))
            for label in labels:
                assert label.get_visible() and label.get_text().strip()
                layer.clear()
                Text.draw(label, layer)
                glyphs = np.asarray(layer.buffer_rgba())[:, :, 3] > 0
                assert glyphs.any()
                overlap = np.count_nonzero(glyphs & ink)
                assert overlap == 0, f"legend sample overlaps {label.get_text()!r} in {overlap} pixels at {dpi:g} dpi"
    finally:
        fig.set_dpi(original)


def _check_samples(scene, size, symbols="s", font=8, extra=(), width=None):
    ax = scene.curves[0].handle.axes
    legend = ax.get_legend()
    assert legend.get_visible()
    names = legend.get_texts()
    assert [t.get_text() for t in names] == [c.name for c in scene.curves]
    assert all(t.get_fontsize() == font for t in names)
    _check_ink(scene, legend, [*extra, *names])

    for curve, sample in zip(scene.curves, legend.legend_handles, strict=True):
        line = curve.handle
        assert line.get_visible() and sample.get_visible()
        if width is not None:
            assert line.get_linewidth() == width
        assert sample.get_linewidth() == min(line.get_linewidth(), 4)
        assert to_rgba(sample.get_color()) == to_rgba(line.get_color()) == to_rgba(curve.color)
        if size is None:
            assert sample.get_marker() == line.get_marker() == "None"
    if size is None:
        return

    values = scene.runs["markers"].values
    assert values["size"] == [size]
    for curve, sample, symbol, fill in zip(scene.curves, legend.legend_handles, symbols, values["fill"], strict=True):
        line = curve.handle
        assert line.get_marker() == sample.get_marker() == symbol
        assert line.get_markersize() == size
        # The legend reserves 8 pt per sample, even when item 110 restyles the names.
        assert sample.get_markersize() == min(size, 8)
        assert sample.get_markeredgewidth() == line.get_markeredgewidth()
        color = to_rgba(curve.color)
        for artist in (line, sample):
            assert to_rgba(artist.get_markeredgecolor()) == color
            assert to_rgba(artist.get_markerfacecolor()) == (to_rgba("none") if fill == "hollow" else color)


def _square(place, size, *, panel=False):
    cfg = _config(place).set("markers", size=size, shape="square", fill="filled")
    if panel:
        cfg = cfg.set("panel-letter", on=True, place="inside upper left", form="(a)")
    scene = make_plot(cfg, 0)
    assert scene.runs["markers"].values["fill"] == ["filled"]
    return scene


@pytest.mark.parametrize("place,size", [("below", 8), ("below", 32), ("auto", 8), ("auto", 24), (None, 24)])
def test_legend_sample_clears_axis_label_or_panel_letter(place, size):
    scene = _square(place, size, panel=place != "below")
    if place == "below":
        label = scene.curves[0].handle.axes.xaxis.label
    else:
        text, = scene.runs["panel-letter"].values["text"]
        label, = [a for a in scene.texts.artists("corner texts") if a.get_text() == text]
    _check_samples(scene, size, extra=[label])


@pytest.mark.parametrize("place", ["inside", "outside right", "below", "auto", None])
@pytest.mark.parametrize("size", [8, 32])
def test_legend_sample_clears_its_curve_name(place, size):
    _check_samples(_square(place, size), size)


@pytest.mark.parametrize("width", [0.4, 3, 14])
def test_legend_line_without_markers_clears_its_curve_name(width):
    cfg = _config("below").set("markers", on=False).set("curve-thickness", on=True, width=width)
    scene = make_plot(cfg, 0)
    assert len(scene.curves) == 1
    _check_samples(scene, size=None, width=width, extra=[scene.curves[0].handle.axes.xaxis.label])


@pytest.mark.parametrize("place,size,font,width", [
    ("below", 7.5, 6, None), ("outside right", 8.5, 12, None), ("below", 32, 12, None),
    ("below", 8, 8, 3), ("outside right", 32, 6, 14),
])
def test_colored_samples_preserve_shape_and_fill_across_font_sizes(place, size, font, width):
    cfg = (_config(place).set("curve-count", on=True, count=4).set("curve-colors", on=True, palette="bright")
           .set("markers", size=size).set("font-size", on=True, size=font))
    if width is not None:
        cfg = cfg.set("curve-thickness", on=True, width=width)
    scene = make_plot(cfg, 6)  # Four distinct shapes and both fills in one legend.
    assert set(scene.runs["markers"].values["fill"]) == {"filled", "hollow"}
    assert len({c.color for c in scene.curves}) == 4
    _check_samples(scene, size, symbols="so^*", font=font, width=width, extra=[scene.curves[0].handle.axes.xaxis.label])
