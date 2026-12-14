"""Visible ink after the final placement, in pixels of both rendering passes."""
import gc
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
from matplotlib.figure import Figure
from matplotlib.transforms import IdentityTransform

from dscgen import PlotFailed, load, make_plot, readability
from dscgen.texts import Texts, text_in_corner


@pytest.fixture
def drawing():
    fig = Figure(figsize=(4.005, 3.005), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0.2, 0.2, 0.6, 0.6))
    ax.set_xticks([])
    ax.set_yticks([])
    scene = SimpleNamespace(axes={"main": ax}, axes_meta={"main": {"panel": 0}}, panel=0,
                            spec=SimpleNamespace(legend=None, corners_taken=set()), runs={})
    scene.texts = Texts(scene)
    yield scene, fig, ax
    fig.clear()
    gc.collect()


def audit(scene, fig, dpi=150):
    readability.check_readability([scene], fig, dpi)


def pixels(fig, label):
    renderer = RendererAgg(*fig.bbox.size, fig.dpi)
    label.draw(renderer)
    return np.asarray(renderer.buffer_rgba())[::-1, :, 3].copy()


def event_letter(scene, ax, point=(0.5, 0.5), index=0):
    from dscgen.event_texts import plan_labels

    ax.set(xlim=(0, 1), ylim=(0, 1))
    line, = ax.plot([0, 1], [point[1]] * 2)
    plan_labels(scene, [(line, index)])
    label = ax.annotate("H", point, xytext=(0, 4), textcoords="offset points", ha="center", va="bottom")
    return scene.texts.add("event texts", label, 0, index)


@pytest.mark.parametrize("marker", [False, True])
def test_event_ink_moves_off_a_stroke_or_marker(drawing, marker):
    scene, fig, ax = drawing
    if marker:  # an event's own strip is a child axes, not an inset covering the label
        ax = scene.axes["strip 0"] = ax.inset_axes((0, 0, 1, 1))
        scene.axes_meta["strip 0"] = {"panel": 0, "rows": True}
        ax.set_axis_off()
    label = event_letter(scene, ax)
    stroke, = (ax.plot([0.5], [0.56], marker="s", ms=4, ls="none") if marker
               else ax.plot([0, 1], [0.56, 0.56], lw=2))
    fig.set_dpi(150)
    assert np.any((pixels(fig, label) >= 128) & (pixels(fig, stroke) >= 128))
    fig.set_dpi(100)
    audit(scene, fig)
    assert label.xy == (0.5, 0.5) and scene.texts.owner_detail(label) == (0, 0, 0)
    assert label.xyann[0] == 0 and 4 < label.xyann[1] <= 4 + label.get_fontsize()
    fig.set_dpi(150)
    assert not np.any((pixels(fig, label) > 0) & (pixels(fig, stroke) > 0))


@pytest.mark.parametrize("block", ["stroke", "anchor", "frame", "backing", "inset", "word", "leader"])
def test_no_clear_nearby_position_preserves_event_offset(drawing, block):
    scene, fig, ax = drawing
    y = 0.885 if block == "frame" else 0.5
    label = event_letter(scene, ax, (0.5, y))
    ax.axhline(y + 0.06, lw=2)
    if block == "stroke":
        ax.axvline(0.5, lw=10)
    elif block == "anchor":
        event_letter(scene, ax, (0.5, y + 0.16), 1)
    elif block == "backing":
        label.set_bbox({"boxstyle": "square,pad=0", "facecolor": "white"})
    elif block == "inset":
        ax.inset_axes((0.45, 0.64, 0.1, 0.2)).set_axis_off()
    elif block == "word":
        ax.annotate("heating", label.xy, xytext=(5, 17), textcoords="offset points", va="bottom")
    elif block == "leader":
        ax.plot([0.511, 0.6], [0.58, 0.58], lw=0.6, transform=fig.transFigure)
    audit(scene, fig)
    assert label.xyann == (0, 4)


def test_failed_second_check_restores_event_position(drawing, monkeypatch):
    scene, fig, ax = drawing
    label = event_letter(scene, ax)
    ax.axhline(0.56, lw=2)
    original, rejected = readability._check, []

    def reject(scenes, fig, moved):
        if label.xyann[1] > 4 and fig.dpi == 150:
            rejected.append(label.xyann)
            raise PlotFailed("output conflict")
        return original(scenes, fig, moved)

    monkeypatch.setattr(readability, "_check", reject)
    audit(scene, fig)
    assert rejected and fig.dpi == 100
    assert label.xyann == (0, 4) and label not in scene.texts._event_shifts


def test_hidden_artists_and_duplicate_registration(drawing):
    scene, fig, ax = drawing
    t = ax.text(0.5, 0.5, "Tg")
    scene.texts.add("other", t)
    scene.texts.add("event texts", t, 3, 5, 1)
    ax.text(0.5, 0.5, "Tg", visible=False)
    ax.text(0.5, 0.5, "Tg", alpha=0)
    ax.annotate("Tg", (5, 5), xytext=(0.5, 0.5), textcoords="data")
    ax.set_xticks([-2, 2])
    ax.set_xlim(0, 1)
    hidden = ax.inset_axes((0, 0, 1, 1))
    hidden.text(0.5, 0.5, "Tg")
    hidden.set_visible(False)
    audit(scene, fig)
    assert scene.texts.owner_detail(t) == (3, 5, 1)


def test_different_groups_on_child_and_parent(drawing):
    scene, fig, ax = drawing
    child = ax.inset_axes((0, 0, 1, 1))
    child.set_axis_off()
    scene.texts.add("other", child.text(0.5, 0.5, "cooling"))
    scene.texts.add("event texts", ax.text(0.5, 0.5, "onset"))
    with pytest.raises(PlotFailed, match=r"collision at 100 dpi .* px: panel 0") as error:
        audit(scene, fig)
    assert all(t in str(error.value) for t in ("cooling", "onset", "inset"))


def test_clear_white_space_despite_intersecting_boxes_and_leader(drawing):
    scene, fig, ax = drawing
    a = ax.annotate("A       ", (0.75, 0.2), xytext=(0.4, 0.5), arrowprops={"arrowstyle": "->"})
    b = ax.text(0.4, 0.5, "       B")
    assert a.get_window_extent(fig.canvas.get_renderer()).overlaps(b.get_window_extent(fig.canvas.get_renderer()))
    assert not np.any((pixels(fig, a) > 0) & (pixels(fig, b) > 0))
    audit(scene, fig)


@pytest.mark.parametrize("frameon", [True, False])
def test_foreign_text_in_legend_field_without_hitting_legend_labels(drawing, frameon):
    scene, fig, ax = drawing
    ax.plot([0, 1], label="sample")
    legend = ax.legend(loc="center", title="Series", frameon=frameon, borderpad=1.5)
    scene.texts.add("curve names", legend.get_title())
    audit(scene, fig)
    fig.canvas.draw()
    x, y = legend.get_window_extent(fig.canvas.get_renderer()).p0
    ax.text(x + 5, y + 5, "x", transform=IdentityTransform(), fontsize=6)
    with pytest.raises(PlotFailed, match="legend"):
        audit(scene, fig)


def test_axis_tick_and_label_after_styling(drawing):
    scene, fig, ax = drawing
    ax.set_xticks([0.5], ["100"])
    ax.set_xlabel("Temperature")
    ax.xaxis.labelpad = -10
    scene.texts.style("axis labels", fontsize=13, fontweight="bold")
    scene.texts.apply_styles()
    with pytest.raises(PlotFailed) as error:
        audit(scene, fig)
    assert "Temperature" in str(error.value) and "100" in str(error.value)


def test_ink_outside_canvas_not_blank_advance(drawing):
    scene, fig, ax = drawing
    ax.text(395, 100, "A       ", ha="right", transform=IdentityTransform())
    t = ax.text(-12, 150, "       B", transform=IdentityTransform())
    audit(scene, fig, 100)
    t.set_text("B")
    with pytest.raises(PlotFailed, match="outside canvas.*100 dpi"):
        audit(scene, fig)


def test_only_output_dpi_conflicts_and_layout_dpi_is_restored(drawing):
    scene, fig, ax = drawing
    ax.text(0.5, 0.5, "X")
    ax.text(300.375, 225.375, "XX", transform=IdentityTransform())
    audit(scene, fig, 100)
    with pytest.raises(PlotFailed, match="collision at 150 dpi"):
        audit(scene, fig)
    assert fig.dpi == 100


def test_touching_ink_with_transparent_backings(drawing):
    scene, fig, ax = drawing
    frame = {"facecolor": "none", "edgecolor": "none"}
    left = ax.text(100, 100, "H", fontsize=24, transform=IdentityTransform(), bbox=frame)
    right = ax.text(200, 100, "H", fontsize=24, transform=IdentityTransform(), bbox=frame)
    a, b = [np.nonzero(pixels(fig, t) >= 128)[1] for t in (left, right)]
    right.set_x(200 + a.max() - b.min() + 1)
    with pytest.raises(PlotFailed, match="collision"):
        audit(scene, fig, 100)
    right.set_x(right.get_position()[0] + 3)
    audit(scene, fig, 100)


def test_contact_with_opaque_backing_only(drawing):
    scene, fig, ax = drawing
    ax.text(0.5, 0.5, "X", bbox={"boxstyle": "square,pad=1", "edgecolor": "none", "facecolor": "white"})
    ax.text(0.5, 0.5, "Y ", ha="right")
    with pytest.raises(PlotFailed, match="collision"):
        audit(scene, fig)


def test_labels_on_separate_panels_share_the_canvas(drawing):
    scene, fig, ax = drawing
    other = fig.add_axes((0.2, 0.2, 0.6, 0.6))
    other.set_axis_off()
    scene.axes["lower"] = other
    scene.axes_meta["lower"] = {"panel": 1}
    ax.text(0.5, 0.5, "Tg")
    scene.texts.add("other", other.text(0.5, 0.5, "Tc"))
    with pytest.raises(PlotFailed) as exc:
        audit(scene, fig)
    assert all(t in str(exc.value) for t in ("panel 0 main", "panel 1 lower"))


def test_corner_stack_moves_as_one_without_changing_text_owners(drawing):
    scene, fig, ax = drawing
    texts = [text_in_corner(scene, word, "upper left", curve=i) for i, word in enumerate(("mass", "rate"))]
    blocker = ax.text(0.02, 0.98, "mass", va="top")
    renderer = fig.canvas.get_renderer()
    scene.texts.separate(fig)
    original = np.array([a.xyann for a in texts])
    assert texts[0].get_window_extent(renderer).overlaps(blocker.get_window_extent(renderer))
    audit(scene, fig)
    shifts = np.array([a.xyann for a in texts]) - original
    assert np.allclose(shifts[0], shifts[1]) and np.any(shifts[0])
    for i, a in enumerate(texts):
        assert scene.texts.owner(a) == (i, None)
        assert not a.get_window_extent(renderer).overlaps(blocker.get_window_extent(renderer))


@pytest.mark.parametrize("rotation", [0, 40, 90])
def test_local_ink_matches_independent_full_canvas_render(drawing, rotation):
    scene, fig, ax = drawing
    label = ax.text(0.5, 0.5, "ΔH = 1.2 J/g\nTg", style="italic", rotation=rotation, ha="center",
                    fontweight="bold", clip_on=True)
    for dpi in (100, 150):
        fig.set_dpi(dpi)
        renderer = fig.canvas.get_renderer()
        mark, = readability._marks([scene], fig, renderer)
        x, y, w, h = mark.bounds
        image = pixels(fig, label)
        assert np.array_equal(mark.masks[0], image[y:y+h, x:x+w])
        assert np.count_nonzero(image) == np.count_nonzero(mark.masks[0])


@pytest.mark.parametrize("keys", [[], ["curve-count", "name-place", "names-heading"], ["panels", "right-scale"]])
def test_no_change_to_passing_plot(monkeypatch, keys):
    from dscgen import inspect_geometry

    cfg = load().only(keys)
    seed = 1
    if "name-place" in keys:
        seed = 4
        cfg = cfg.set("curve-count", count=1).set("name-place", place="letters")
        report = inspect_geometry(cfg, seed)
        assert report["status"] == "ok" and not report["adjustments"]
        assert len(report["checks"]) == 2 and not any(c["contacts"] for c in report["checks"])
    if "panels" in keys:
        cfg = cfg.set("panels", rows=2, cols=1)
    checked = make_plot(cfg, seed)
    calls = []
    monkeypatch.setattr(readability, "check_readability", lambda scenes, fig, dpi: calls.append((fig.dpi, dpi)))
    reference = make_plot(cfg, seed)
    assert calls == [(100, checked.spec.dpi)]
    assert checked.png == reference.png
    for p, q in zip(checked.panels, reference.panels, strict=True):
        assert p.geometry == q.geometry
        assert np.array_equal(p.points["xy"], q.points["xy"])


@pytest.mark.parametrize("seed", [0, 4])
def test_legend_slides_past_curve_letter_without_moving_or_renaming_it(seed):
    cfg = (load().only(["curve-count", "name-place", "names-heading"])
           .set("curve-count", count=3).set("name-place", place="letters"))
    scene = make_plot(cfg, seed)
    ax = scene.curves[0].handle.axes
    key = ax.get_legend()
    assert scene.layout["corner"] == "upper left"
    fig = ax.figure
    for dpi in (fig.dpi, scene.spec.dpi):
        fig.set_dpi(dpi)
        FigureCanvasAgg(fig).draw()
        renderer = fig.canvas.get_renderer()
        box = key.get_window_extent(renderer)
        assert ax.bbox.contains(*box.p0) and ax.bbox.contains(*box.p1)
        assert box.x1 < ax.bbox.x0 + ax.bbox.width / 2
        assert box.y0 > ax.bbox.y0 + ax.bbox.height / 2
        for i, t in enumerate(key.get_texts()):
            assert scene.texts.owner(t)[0] == i
            assert t.get_text() == scene.curves[i].name
        for t in ax.texts:
            assert not box.overlaps(t.get_window_extent(renderer))
