"""Zoom-fragment placement with mandatory labels on shared scales."""
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from dscgen import PlotFailed, load, make_plot
from dscgen.mutators.zoom_fragment import GAP, check_cover, extra_gap
from dscgen.texts import text_box


def settings(count, *keys):
    return (load().only(["event-number", "curve-count", "zoom-fragment", *keys])
            .set("event-number", count=[0, 8]).set("curve-count", count=count))


def test_fragment_leaves_room_for_both_scales_and_the_arrow():
    keys = ("signal-strength step-width start-hook curve-left-end scan-rate y-unit right-scale y-title-turn "
            "axis-text-color tick-step curve-thickness markers name-results legend-place panels panel-letter "
            "event-letter top-mark dpi").split()
    scene = make_plot(settings(12, *keys), 400002274)
    assert scene.image.size == (1350, 1200)
    assert len(scene.panels) == 2
    for panel, side, count in zip(scene.panels, ("below", "above"), (57, 35)):
        values = panel.runs["zoom-fragment"].values
        assert values["side"] == [side] and values["gap"] == [GAP]
        curve, branch, _ = values["event"][0]
        main = panel.curves[curve].lines[branch].handle.axes
        inset, = main.child_axes
        arrow, = (a.arrow_patch for a in main.texts if getattr(a, "arrow_patch", None) is not None)
        texts = panel.texts.artists("event texts")
        assert len(texts) == count and len({a.axes for a in texts}) == 2
        fig = main.figure
        FigureCanvasAgg(fig)
        for dpi in (100, scene.spec.dpi):
            fig.set_dpi(dpi)
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            path = arrow.get_path().transformed(arrow.get_transform())
            for a in texts:
                box = text_box(a, renderer)
                assert a.get_visible() and not inset.bbox.overlaps(box)
                assert not path.intersects_bbox(box, filled=False)


def test_extra_room_preserves_the_drawn_event_and_scale():
    keys = "event-heat y-sign return-loop y-margin line-breaks step-width height-ratio base-level decimal-sign".split()
    cfg = settings(9, "direction-arrow", *keys).set("direction-arrow", kind="head on curve")
    scene = make_plot(cfg, 400007843)
    values = scene.runs["zoom-fragment"].values
    assert values["event"] == [[7, 0, 3]]
    assert values["length"] == pytest.approx([2.0173078284974144])
    assert values["magnification"] == pytest.approx([2.0209013550136863])
    assert len(scene.texts.artists("event texts")) == 8
    main = scene.curves[7].handle.axes
    assert main.yaxis_inverted() and values["side"] == ["below"]
    inset, = main.child_axes
    xy = inset.lines[0].get_xydata()
    points = main.transData.transform(xy)
    enlarged = inset.transData.transform(xy)
    np.testing.assert_allclose(points[:, 0], enlarged[:, 0])
    assert np.ptp(enlarged[:, 1]) / np.ptp(points[:, 1]) == pytest.approx(values["magnification"][0])
    gap = (points[:, 1].min() - inset.bbox.y1) / main.bbox.height
    assert gap > GAP and gap == pytest.approx(values["gap"][0])


def test_clearance_only_counts_labels_in_the_fragments_path():
    fragment = (20, 40, 50, 60)
    other = [(4, 36, 20, 59), (51, 41, 58, 60), (25, 62, 33, 75)]
    assert extra_gap(other, fragment, True, 2, 100) == 0
    boxes = other + [(25, 35, 40, 45)]
    assert extra_gap(boxes, fragment, True, 2, 100) == pytest.approx(7 / 85)
    assert extra_gap(boxes, fragment, False, 2, 100) == pytest.approx(27 / 85)


@pytest.mark.parametrize("seed", [4, 8])
def test_opaque_fragment_preserves_each_curve_name(seed):
    cfg = (settings(4, "name-place").set("event-number", count=2).set("name-place", place="above")
           .set("zoom-fragment", length=6, arrow="no"))
    scene = make_plot(cfg, seed)
    ax = scene.curves[0].handle.axes
    inset, = ax.child_axes
    fig = ax.figure
    FigureCanvasAgg(fig)
    fig.set_dpi(scene.spec.dpi)
    labels = scene.texts.artists("curve names")
    assert len(labels) == 4

    def pixels():
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba()).copy()

    def ink():
        full = pixels()
        masks = []
        for label in labels:
            assert label.get_visible()
            label.set_visible(False)
            masks.append(np.any(full != pixels(), axis=2))
            label.set_visible(True)
        return masks

    with_fragment = ink()
    inset.set_visible(False)
    for actual, expected in zip(with_fragment, ink()):
        assert expected.any() and np.array_equal(actual, expected)


def test_final_guard_respects_the_actual_layer_of_a_late_label():
    fig = Figure(figsize=(3, 2))
    FigureCanvasAgg(fig)
    scene = SimpleNamespace(panel=0, panels=[SimpleNamespace(spec=SimpleNamespace(dpi=150))])
    ax = fig.subplots()
    inset = ax.inset_axes((0.2, 0.2, 0.6, 0.6))
    inset.axis("off")
    cover = inset.add_patch(Rectangle((0, 0), 1, 1, transform=inset.transAxes, facecolor="white"))
    late = ax.text(0.5, 0.5, "late", ha="center", va="center")
    with pytest.raises(PlotFailed, match="hides 'late'"):
        check_cover(scene, fig, inset)
    late.set_zorder(inset.get_zorder() + 1)
    check_cover(scene, fig, inset)
    late.set_zorder(3)
    cover.set_facecolor("none")
    check_cover(scene, fig, inset)
