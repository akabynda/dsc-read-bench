"""Fit the recorded texts on the final raster, including dense panels and strips."""
import io

import numpy as np
import pytest
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image, ImageFont

from dscgen import PlotFailed, load, make_plot
from dscgen.mutators.page_text import typeset


def saved_renderer(scene):
    fig = scene.curves[0].handle.figure
    fig.set_dpi(scene.spec.dpi)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    return canvas.get_renderer()


@pytest.mark.parametrize("seed", [5, 15])
@pytest.mark.parametrize("comma", [False, True])
def test_full_mass_list_and_title_inside_frame(seed, comma):
    cfg = load().only(["curve-count", "mass-text"] + (["decimal-sign"] if comma else []))
    s = make_plot(cfg.set("curve-count", count=15), seed)
    renderer = saved_renderer(s)
    (a,) = s.texts.artists("corner texts")
    sep = "; " if comma else ", "
    masses = sep.join(str(c.mass_mg).replace(".", "," if comma else ".") for c in s.curves)
    text = a.get_text().replace("\n", " ")
    assert text == s.runs["mass-text"].values["text"][0] and text.endswith(masses + " mg")
    assert all(line.endswith(sep.rstrip()) for line in a.get_text().splitlines()[:-1])
    box = a.get_window_extent(renderer)
    assert all(a.axes.bbox.contains(*xy) for xy in box.get_points())
    assert all(a.figure.bbox.contains(*xy) for xy in a.axes.title.get_window_extent(renderer).get_points())
    for curve in s.curves:
        path = curve.handle.get_transform().transform_path(curve.handle.get_path())
        assert not path.intersects_bbox(box.padded(1), filled=False)


@pytest.mark.parametrize("extra", [[], ["proportions"]])
def test_second_title_fits_at_save_dpi(extra):
    cfg = load().only(["curve-count", "event-number", "panels", "scan-rate", "name-place", "name-results",
                       "font-family", *extra]).set("curve-count", count=8).set("event-number", count=[0, 8])
    s = make_plot(cfg, 400011136)
    assert s.grid == (2, 1)
    renderer = saved_renderer(s)
    for p in s.panels:
        title = p.curves[0].handle.axes.title
        assert title.get_text() == p.title_text
        assert p.title_text.replace("\n", " ") == p.spec.title.text(p.spec.numbers)
        box = title.get_window_extent(renderer)
        assert 0 <= box.x0 < box.x1 <= s.geometry["size"][0]


def test_title_too_wide_for_its_column_fails():
    cfg = load().only(["panels", "plot-title-visible"]).set("panels", rows=1, cols=2)
    cfg = cfg.set("plot-title-visible", template=["{substance}"], lines=["one"])
    cfg = cfg.update({"words": {"substances": ["W" * 250]}})
    with pytest.raises(PlotFailed, match="title does not fit its column"):
        make_plot(cfg, 0)


@pytest.mark.parametrize("seed", [0, 3, 6])
def test_whole_page_columns_leave_the_source_block_intact(seed):
    cfg = load().set("panels", rows=2, cols=1).set("caption", lines=10)
    cfg = cfg.set("page-text", sides=3, lines=12, cut=["whole"])
    base = make_plot(cfg.only(["panels", "caption"]), seed)
    s = make_plot(cfg.only(["panels", "caption", "page-text"]), seed)
    values = s.runs["page-text"].values
    edges = values["edges"][0]
    size = values["font_size"][0]
    font = ImageFont.truetype(font_manager.findfont("DejaVu Serif"), size)
    w, h = base.image.size
    col, gap = round(0.33 * w), round(0.02 * w)
    for side, lines in zip(edges, values["text"]):
        assert len(lines) == 12
        width = col if side in ("left", "right") else s.image.size[0]
        for line in lines:
            x0, _, x1, _ = font.getbbox(line)
            assert 0 <= x0 + gap < x1 + gap <= width
    dx = col if "left" in edges else 0
    dy = 12 * round(1.25 * size) + size if "top" in edges else 0
    block = Image.open(io.BytesIO(s.output)).crop((dx, dy, dx + w, dy + h))
    assert np.array_equal(np.asarray(block), np.asarray(Image.open(io.BytesIO(base.output))))
    assert np.allclose(s.image.xy, base.image.xy + (dx, dy))


def test_whole_word_too_wide_at_minimum_size():
    with pytest.raises(PlotFailed, match="page text.*8 px"):
        typeset(["observations"], [5], 1, 10, False)


def strips(extra):
    cfg = load().only(["curve-count", "event-number", "strips", "name-place", *extra])
    return cfg.set("curve-count", count=4).set("event-number", count=[0, 8])


def test_leaders_fit_their_own_strips_after_layout():
    s = make_plot(strips(["panels"]), 400003904)
    renderer = saved_renderer(s)
    count = 0
    for panel in s.panels:
        if panel.runs["name-place"].values["place"] != ["aside with a line"]:
            continue
        for c in panel.curves:
            (a,) = panel.texts.artists("curve names", c)
            ax = c.handle.axes
            assert a.axes is ax and all(ax.bbox.contains(*xy) for xy in a.get_window_extent(renderer).get_points())
            (line,) = [t for t in ax.texts if t is not a and not t.get_text() and t.xy == a.xy]
            assert line.arrow_patch is not None and line.xyann == a.xyann
            assert a.xy[1] == pytest.approx(np.interp(a.xy[0], c.x, c.y_clean))
            count += 1
    assert count == 8


@pytest.mark.parametrize("place", ["letters", "start", "end"])
def test_end_names_stack_by_strip(place):
    cfg = strips([])
    s = make_plot(cfg if place == "letters" else cfg.set("name-place", place=[place]), 400003905)
    renderer = saved_renderer(s)
    for c, letter in zip(s.curves, "abcd"):
        ax = c.handle.axes
        (a,) = [t for t in s.texts.artists("curve names", c) if t.axes is ax]
        box = a.get_window_extent(renderer)
        assert a.get_text() == (letter if place == "letters" else c.name)
        assert all(ax.bbox.contains(*xy) for xy in box.get_points())
        y = ax.transData.transform(a.xy)[1]
        assert max(box.y0 - y, y - box.y1) <= 2 * box.height
        if place == "letters":
            (legend,) = [ax.get_legend() for ax in a.figure.axes if ax.get_legend()]
            assert legend.legend_handles[c.index].get_text() == letter
            assert legend.get_texts()[c.index].get_text() == c.name
            assert not box.overlaps(legend.get_window_extent(renderer))
            assert legend.get_window_extent(renderer).x0 > legend.axes.bbox.x0 + legend.axes.bbox.width / 2
