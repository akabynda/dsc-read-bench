"""Geometry shared by labels, strips, insets and right scales."""
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from dscgen import MUTATORS, load, make_plot
from dscgen.draw import cover_boxes
from dscgen.labels import columns, rows
from dscgen.texts import Texts

from .helpers import reference, with_test_mutators


def scene_for(axes, added=()):
    return SimpleNamespace(axes=axes, axes_meta={name: {"rows": name == "main"} for name in axes},
                           texts=SimpleNamespace(_added={"other": list(added)}))


def test_inset_cover_includes_tick_numbers_and_axis_labels():
    fig, main = plt.subplots()
    try:
        inset = main.inset_axes((0.4, 0.4, 0.4, 0.4))
        inset.set(xlabel="Inset temperature", ylabel="Inset signal")
        fig.canvas.draw()
        boxes = cover_boxes(scene_for({"main": main, "inset": inset}), fig)
        for artist in [inset.xaxis.label, inset.yaxis.label, *inset.get_yticklabels()]:
            box = artist.get_window_extent(fig.canvas.get_renderer())
            point = (box.x0 + box.width / 2, box.y0 + box.height / 2)
            assert any(b.contains(*point) for b in boxes)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("transparent", [True, False])
def test_full_box_without_rows_only_covers_when_opaque(transparent):
    fig, main = plt.subplots()
    try:
        other = main.twinx()
        other.patch.set_visible(True)
        other.patch.set_alpha(0 if transparent else 1)
        fig.canvas.draw()
        boxes = cover_boxes(scene_for({"main": main, "other": other}), fig)
        middle = main.transAxes.transform((0.5, 0.5))
        assert any(b.contains(*middle) for b in boxes) is not transparent
    finally:
        plt.close(fig)


def test_registered_text_cover_includes_its_frame():
    fig, ax = plt.subplots()
    try:
        text = ax.text(0.5, 0.5, "text", bbox={"boxstyle": "square,pad=2", "facecolor": "white"})
        fig.canvas.draw()
        glyphs = text.get_window_extent(fig.canvas.get_renderer())
        frame = text.get_bbox_patch().get_window_extent(fig.canvas.get_renderer())
        point = ((frame.x0 + glyphs.x0) / 2, (glyphs.y0 + glyphs.y1) / 2)
        assert not glyphs.contains(*point) and frame.contains(*point)
        assert any(b.contains(*point) for b in cover_boxes(scene_for({"main": ax}, [text]), fig))
    finally:
        plt.close(fig)


def test_locators_are_current_before_text_separation(monkeypatch):
    original = Texts.separate
    checked = []

    def separate(texts, fig):
        for ax in texts.scene.axes.values():
            locator = ax.get_axes_locator()
            if locator is not None:
                assert ax.get_position().bounds == pytest.approx(locator(ax, fig.canvas.get_renderer()).bounds)
                checked.append(ax)
        return original(texts, fig)

    monkeypatch.setattr(Texts, "separate", separate)
    cfg = load().only(["curve-count", "strips"]).set("curve-count", count=3)
    make_plot(cfg, 7)
    assert len(checked) == 3


def test_mass_axes_has_no_rows_or_false_full_plot_cover():
    scene = make_plot(load().only(["second-quantity"]), 4)
    assert not scene.geometry["axes"]["mass"]["rows"]
    assert not any(len(n) == 2 and n[1] == "mass" for n in scene.points["names"])
    (row,) = rows(scene, "test.png", columns(MUTATORS))
    assert row["axis"] == "main"
    assert not any(row[k] for k in ("onset_covered", "peak_covered", "tg_covered") if row[k] is not None)


@pytest.mark.parametrize("panels", [False, True])
def test_title_distance_keeps_under_panel_letters_on_the_same_canvas(monkeypatch, panels):
    original_layout, original_save = Figure.tight_layout, Figure.savefig
    before, after = [], []

    def layout(fig, *args, **kwargs):
        result = original_layout(fig, *args, **kwargs)
        before.append(fig.bbox.size.copy())
        before.extend(ax.get_window_extent().size.copy() for ax in fig.axes)
        return result

    def save(fig, *args, **kwargs):
        fig.canvas.draw()
        box = fig.get_tightbbox(fig.canvas.get_renderer())
        width, height = fig.get_size_inches()
        assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= width and box.y1 <= height
        after.append(fig.bbox.size.copy())
        for ax in fig.axes:
            after.append(ax.get_window_extent().size.copy())
            letter, = ax.texts
            label = ax.xaxis.label.get_window_extent(fig.canvas.get_renderer())
            mark = letter.get_window_extent(fig.canvas.get_renderer())
            assert (label.y0 - mark.y1) * 72 / fig.dpi == pytest.approx(4)
            assert label.x0 + label.x1 == pytest.approx(mark.x0 + mark.x1)
            assert not any(mark.overlaps(other.get_tightbbox(fig.canvas.get_renderer()))
                           for other in fig.axes if ax is not other)
        return original_save(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, "tight_layout", layout)
    monkeypatch.setattr(Figure, "savefig", save)
    keys = ["title-distance", "panel-letter"] + (["panels"] if panels else [])
    cfg = load().only(keys).set("title-distance", distance=60).set("panel-letter", place="under the plot")
    cfg = cfg.set("panels", rows=2, cols=2)
    make_plot(cfg, 3)
    np.testing.assert_array_equal(after[0], before[0])
    assert len(before) == len(after) == (5 if panels else 2)
    assert np.all(np.asarray(after[1:]) > 0) and np.all(np.asarray(after[1:]) < np.asarray(before[1:]))


@pytest.mark.parametrize("inverted", [False, True])
def test_own_strip_scales_apply_vertical_margins(inverted):
    keys = ["strips", "curve-count", "y-margin"] + (["y-sign"] if inverted else [])
    cfg = load().only(keys).set("strips", scales="own scales").set("curve-count", count=3)
    cfg = cfg.set("y-margin", margin=[0.1, 0.3])
    scene = make_plot(cfg, 5)
    for curve in scene.curves:
        low = min(np.nanmin(line.y) for line in curve.lines)
        high = max(np.nanmax(line.y) for line in curve.lines)
        a, b = scene.spec.limits["y"].margins
        expected = (low - a * (high - low), high + b * (high - low))
        if scene.spec.limits["y"].inverted:
            expected = expected[::-1]
        assert scene.geometry["axes"][curve.axes_name]["ylim"] == pytest.approx(expected)


@pytest.mark.parametrize("scales", ["one scale", "own scales"])
def test_strips_record_incompatible_combined_limits(scales):
    cfg = load().only(["strips", "curve-count", "cut-tip", "y-margin"])
    cfg = cfg.set("strips", scales=scales).set("curve-count", count=3).set("y-margin", margin=0.2)
    scene = make_plot(cfg, 5)
    (override,) = scene.runs["strips"].values["overridden_limits"]
    assert override["limits"] == list(scene.spec.limits["y"].limits)
    assert override["cut"] == list(scene.spec.limits["y"].cut)
    assert bool(override.get("margins")) == (scales == "one scale")
    assert override["reason"]


def test_strip_ticks_and_numbers_follow_the_moved_spine(monkeypatch):
    original = Figure.savefig
    checked = []

    def save(fig, *args, **kwargs):
        fig.canvas.draw()
        for main in fig.axes:
            for strip in main.child_axes:
                assert strip.spines["left"].get_position() == ("axes", -0.12)
                x = strip.transAxes.transform((-0.12, 0))[0]
                for tick in strip.yaxis.get_major_ticks():
                    drawn = tick.tick1line.get_transform().transform(tick.tick1line.get_xydata())
                    assert drawn[0, 0] == pytest.approx(x)
                    if tick.label1.get_visible():
                        assert tick.label1.get_window_extent(fig.canvas.get_renderer()).x1 < x
                checked.append(strip)
        return original(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", save)
    cfg = load().only(["strips", "curve-count", "axis-line-place"]).set("curve-count", count=3)
    cfg = cfg.set("axis-line-place", place="outside", which="vertical", distance=0.12)
    make_plot(cfg, 5)
    assert len(checked) == 3


@pytest.mark.parametrize("distance", [4, 60])
def test_horizontal_y_labels_do_not_enter_a_neighbour_panel(monkeypatch, distance):
    original = Figure.savefig

    def save(fig, *args, **kwargs):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax in fig.axes:
            label = ax.yaxis.label.get_window_extent(renderer)
            for other in fig.axes:
                if ax is not other:
                    assert not label.overlaps(other.get_tightbbox(renderer))
        return original(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", save)
    cfg = load().only(["panels", "y-title-turn", "title-distance", "font-size"])
    cfg = cfg.set("panels", rows=2, cols=2).set("y-title-turn", turn="horizontal")
    cfg = cfg.set("title-distance", distance=distance).set("font-size", size=10)
    make_plot(cfg, 0)


def test_line_range_includes_branches_and_ignores_record_gaps():
    from dscgen.axes import line_range
    curve = SimpleNamespace(lines=[SimpleNamespace(y=[1, 2, np.nan]), SimpleNamespace(y=[-4, 7, np.nan])])
    assert line_range(curve) == (-4, 7)
    assert line_range(curve, lambda line: -np.asarray(line.y)) == (-7, 4)


def test_decoration_does_not_change_limits_or_layout():
    from dscgen.draw import add_decoration
    fig, ax = plt.subplots()
    try:
        ax.plot([0, 1], [1, 3])
        fig.tight_layout()
        limits = (*ax.get_xlim(), *ax.get_ylim())
        data = ax.dataLim.extents.copy()
        tight = fig.get_tightbbox(fig.canvas.get_renderer()).extents.copy()
        artist = Line2D([-100, 100], [-50, 50], clip_on=False, transform=ax.transData)
        assert add_decoration(ax, artist) is artist
        ax.autoscale_view()
        assert (*ax.get_xlim(), *ax.get_ylim()) == limits
        np.testing.assert_array_equal(ax.dataLim.extents, data)
        np.testing.assert_array_equal(fig.get_tightbbox(fig.canvas.get_renderer()).extents, tight)
        assert not artist.get_in_layout()
    finally:
        plt.close(fig)


@pytest.mark.parametrize("colored", [False, True])
@pytest.mark.parametrize("place", ["start", "end"])
def test_core_curve_names_are_black_until_item_71_colors_them(place, colored):
    with with_test_mutators() as cfg:
        keys = ["test-names", "curve-count"] + (["name-color"] if colored else [])
        cfg = cfg.only(keys).set("test-names", place=place).set("curve-count", count=3)
        scene = make_plot(cfg.set("name-color", colored="name"), 4)
    texts = scene.texts.artists("curve names")
    assert len(texts) == 3
    assert any(to_hex(curve.color) != "#000000" for curve in scene.curves)
    for text in texts:
        curve = scene.curves[scene.texts.owner(text)[0]]
        assert to_hex(text.get_color()) == to_hex(curve.color if colored else "black")


@pytest.mark.parametrize("seed", [1001, 1004, 1010, 1015])
def test_all_off_png_matches_the_benchmark(tmp_path, seed):
    target = tmp_path / "reference.png"
    reference(seed, target)
    assert make_plot(load(), seed).output == target.read_bytes()


def test_title_distance_keeps_external_right_legends(monkeypatch):
    original = Figure.savefig
    found = []

    def save(fig, *args, **kwargs):
        fig.canvas.draw()
        for ax in fig.axes:
            legend = ax.get_legend()
            if legend is not None:
                box = legend.get_window_extent(fig.canvas.get_renderer())
                assert box.x0 > ax.bbox.x1
                assert box.x1 < fig.bbox.x1 and 0 < box.y0 < box.y1 < fig.bbox.y1
                found.append(legend)
        return original(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", save)
    cfg = load().only(["name-place", "legend-place", "title-distance", "curve-count", "font-size"])
    cfg = cfg.set("name-place", place="legend").set("legend-place", place="outside right")
    cfg = cfg.set("title-distance", distance=60).set("curve-count", count=3).set("font-size", size=10)
    make_plot(cfg, 4)
    assert found
