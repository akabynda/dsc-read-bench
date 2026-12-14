"""Item 72's optional search for an inside legend clear of the curves."""
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg

from dscgen import load, make_plot


def _strips(count):
    return (load().only(["curve-count", "strips", "name-place"])
            .set("curve-count", count=count).set("name-place", place="letters"))


def _check_legend(scene, *, covers_curve, check_dividers=False):
    """Draw the original strokes alone so even ink hidden by an opaque legend is measured."""
    fig = scene.curves[0].handle.figure
    main, = fig.axes
    legend = main.get_legend()
    assert legend.get_visible()
    assert [t.get_text() for t in legend.get_texts() if t.get_visible()] == [c.name for c in scene.curves]
    letters = [t for c in scene.curves for t in c.handle.axes.texts if t.get_visible()]
    marked = scene.runs["name-place"].values["place"] == ["letters"]
    assert [t.get_text() for t in letters] == (list("abcdefgh"[:len(scene.curves)]) if marked else [])
    canvas = FigureCanvasAgg(fig)
    original = fig.dpi
    try:
        for dpi in (original, scene.spec.dpi):
            fig.set_dpi(dpi)
            canvas.draw()
            renderer = canvas.get_renderer()
            box = legend.get_window_extent(renderer)
            assert main.bbox.contains(*box.p0) and main.bbox.contains(*box.p1)
            for letter in letters:
                assert not box.overlaps(letter.get_window_extent(renderer)), (dpi, letter.get_text())
            curves = RendererAgg(*fig.bbox.size, dpi)
            for c in scene.curves:
                assert c.handle.get_visible()
                c.handle.draw(curves)
            ink = np.asarray(curves.buffer_rgba())[::-1, :, 3]  # display coordinates increase upwards
            x0, y0 = np.ceil(box.p0).astype(int)
            x1, y1 = np.floor(box.p1).astype(int)
            assert ink[y0:y1, x0:x1].any() == covers_curve, (dpi, box.bounds)
            if check_dividers:
                # The legend background can hide strip boundaries crossing its labels.
                boundaries = RendererAgg(*fig.bbox.size, dpi)
                labels = RendererAgg(*fig.bbox.size, dpi)
                for c in scene.curves:
                    c.handle.axes.spines["top"].draw(boundaries)
                    c.handle.axes.spines["bottom"].draw(boundaries)
                for name in legend.get_texts():
                    name.draw(labels)
                glyphs = np.asarray(labels.buffer_rgba())[:, :, 3] > 0
                assert glyphs.any() and not np.asarray(boundaries.buffer_rgba())[:, :, 3][glyphs].any()
    finally:
        fig.set_dpi(original)


def test_auto_is_opt_in_and_skipped_draws_keep_the_ordinary_legend():
    assert load().mutators["legend-place"] == dict(on=False, p=1, place=["inside", "outside right", "below"])
    cfg = _strips(3)
    ordinary = make_plot(cfg, 5)
    assert make_plot(cfg.set("legend-place", place="auto"), 5).output == ordinary.output
    for p in (0, 0.25):
        skipped = make_plot(cfg.set("legend-place", on=True, p=p, place="auto"), 5)
        assert not skipped.runs["legend-place"].applied
        assert skipped.output == ordinary.output


@pytest.mark.parametrize("markers, seed", [(False, 5), (True, 29)])
def test_auto_clears_strip_curves_reproducibly_without_extra_random_draws(markers, seed):
    if markers:
        # Five strips leave only a narrow band that the initial grid misses.
        cfg = (_strips(5).set("name-place", place="legend").set("name-text", on=True, kind="substance")
               .set("x-margin", on=True, margin=.02).set("markers", on=True, count=12, size=5))
    else:
        cfg = _strips(3)
    ordinary = make_plot(cfg, seed)
    _check_legend(ordinary, covers_curve=True)
    auto = cfg.set("legend-place", on=True, place="auto")
    scene = make_plot(auto, seed)
    run = scene.runs["legend-place"]
    assert run.applied and run.values["place"] == ["auto"]
    rng = np.random.default_rng([seed, 100, 103])  # item 72's value stream
    rng.integers(1)  # only the choice of place
    assert run.rng.bit_generator.state == rng.bit_generator.state
    assert scene.geometry == ordinary.geometry
    for before, after in zip(ordinary.curves, scene.curves, strict=True):
        np.testing.assert_array_equal(before.handle.get_xydata(), after.handle.get_xydata())
    _check_legend(scene, covers_curve=False, check_dividers=markers)
    assert scene.spec.corners_taken == {scene.layout["corner"]}
    assert scene.output != ordinary.output
    assert make_plot(auto, seed).output == scene.output


@pytest.mark.parametrize("count, margin, covers_curve", [(3, 0.25, False), (8, 0.02, True)])
def test_auto_keeps_a_clear_corner_or_falls_back_to_the_readable_legend(count, margin, covers_curve):
    # With eight strips the legend spans a whole strip and is wider than either empty side margin.
    cfg = (_strips(count).set("x-margin", on=True, margin=margin)
           .set("legend-frame", on=True, frame="none"))
    ordinary = make_plot(cfg, 5)
    scene = make_plot(cfg.set("legend-place", on=True, place="auto"), 5)
    _check_legend(scene, covers_curve=covers_curve)
    assert scene.output == ordinary.output
