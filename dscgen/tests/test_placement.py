"""Final placement must keep the original drawing except for accepted label offsets."""
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
from matplotlib.figure import Figure
from matplotlib.text import Annotation

from dscgen import PlotFailed, inspect_geometry, load, make_plot, placement, readability
from dscgen.labels import covered_points
from dscgen.texts import Texts


def test_backing_alone_does_not_move_a_clear_name(monkeypatch):
    cfg = (load().only(["name-place", "text-backing"]).set("name-place", place="start")
           .set("text-backing", density=1))
    with monkeypatch.context() as old:
        old.setattr(placement, "place_labels", lambda *args: None)
        before = inspect_geometry(cfg, 7)
        original = make_plot(cfg, 7)
    assert before["status"] == "ok" and not before["adjustments"]
    assert [c["dpi"] for c in before["checks"]] == [100, 150]
    for check in before["checks"]:
        assert any(o["kind"] == "backing" and o["label"] == "1" for o in check["objects"])
        assert not check["contacts"]
    assert inspect_geometry(cfg, 7) == before
    assert make_plot(cfg, 7).png == original.png


def test_three_letters_clear_strokes_with_the_same_points_and_geometry(monkeypatch):
    cfg = (load().only(["curve-count", "name-place", "names-heading"])
           .set("curve-count", count=3).set("name-place", place="letters"))
    with monkeypatch.context() as old:
        old.setattr(placement, "place_labels", lambda *args: None)
        before = inspect_geometry(cfg, 1)
        original = make_plot(cfg, 1)
    after = inspect_geometry(cfg, 1)
    checked = make_plot(cfg, 1)
    assert checked.png == make_plot(cfg, 1).png
    assert checked.geometry == original.geometry
    assert checked.points["names"] == original.points["names"]
    assert checked.points["axes"] == original.points["axes"]
    assert covered_points(checked) == covered_points(original)
    # Each moved letter has four cover corners, measured down from the top of the output image.
    delta = checked.points["xy"] - original.points["xy"]
    moved = np.any(delta != 0, axis=1)
    assert all(name[0].startswith("cover_") for name, shifted in zip(checked.points["names"], moved) if shifted)
    expected = [m["shift_pt"][1] * (-checked.spec.dpi / 72) for m in after["adjustments"]]
    assert not delta[:, 0].any()
    np.testing.assert_allclose(np.sort(delta[moved, 1]), np.repeat(sorted(expected), 4), rtol=0, atol=1e-10)
    assert before["status"] == after["status"] == "ok" and before["panels"] == after["panels"]
    assert [c["dpi"] for c in after["checks"]] == [100, 150]
    for first, last in zip(before["checks"], after["checks"], strict=True):
        assert any(c["rule"] == "text-curve" and c["pixels"] > 0 for c in first["contacts"])
        assert not last["contacts"]
        for kind in ("legend", "curve", "marker"):
            assert [o for o in first["objects"] if o["kind"] == kind] == [
                o for o in last["objects"] if o["kind"] == kind]
    assert after["adjustments"] and all(m["kind"] == "name" and m["shift_pt"][0] == 0
                                        for m in after["adjustments"])

    def anchors(scene):
        return [(a.xy, a.get_ha(), scene.texts.owner_detail(a))
                for a in scene.texts.artists("curve names") if isinstance(a, Annotation)]

    assert anchors(original) == anchors(checked)


@pytest.fixture
def drawing():
    fig = Figure(figsize=(4, 3), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((.1, .1, .8, .8), xlim=(0, 1), ylim=(0, 1))
    ax.set_xticks([])
    ax.set_yticks([])
    run = SimpleNamespace(values={"place": ["end"]})
    scene = SimpleNamespace(axes={"main": ax}, axes_meta={"main": {"panel": 0}}, panel=0,
                            spec=SimpleNamespace(names="custom"), runs={"name-place": run})
    scene.texts = Texts(scene)
    yield scene, fig, ax
    fig.clear()


@pytest.mark.parametrize("kind", ["end", "rate", "both"])
def test_endpoint_order_nearest_and_clearance_at_both_densities(drawing, kind):
    scene, fig, ax = drawing
    labels = []
    scene.texts.rate_labels = []
    for i, y in enumerate((.32, .68)):
        if kind != "rate":
            name = ax.annotate(f"A{i}", (.95, y), xytext=(0, -8), textcoords="offset points",
                               ha="right", va="center")
            labels.append(scene.texts.add("curve names", name, i))
        if kind != "end":
            rate = ax.annotate("10 K/min", (.95, y), xytext=(0, 4), textcoords="offset points",
                               ha="right", va="bottom")
            labels.append(scene.texts.add("other", rate, i))
            scene.texts.rate_labels.append(rate)
        ax.axhline(y + (9 if kind == "rate" else -8) * 100 / 72 / ax.bbox.height, lw=2)
    old = [(a.xy, a.xyann) for a in labels]
    layout = placement.SceneLayout([scene], fig, 150)
    placement._place_endpoints(layout)
    assert fig.dpi == 100 and [a.xy for a in labels] == [xy for xy, _ in old]
    assert any(a.xyann != pos for a, (_, pos) in zip(labels, old))
    for d in layout.densities:
        with layout.at(d) as renderer:
            fig.draw(renderer)
            layer = RendererAgg(*fig.bbox.size, d)
            for line in ax.lines:
                line.draw(layer)
            curves = np.asarray(layer.buffer_rgba())[:, :, 3] > 0
            previous = -np.inf
            anchors = [ax.transData.transform(a.xy)[1] for a in labels]
            for a, own in zip(labels, anchors):
                box = a.get_window_extent(renderer)
                center = (box.y0 + box.y1) / 2
                assert abs(center - own) == min(abs(center - v) for v in anchors)
                assert previous < box.y0 and max(box.y0 - own, own - box.y1) <= 2 * box.height
                previous = box.y1
                layer.clear()
                a.draw(layer)
                assert not (curves & (np.asarray(layer.buffer_rgba())[:, :, 3] > 0)).any()


def test_no_solution_and_rejected_export_move_restore_checked_offsets(drawing, monkeypatch):
    scene, fig, ax = drawing
    label = ax.annotate("A", (.95, .5), xytext=(0, 8), textcoords="offset points", ha="right", va="center")
    scene.texts.add("curve names", label, 0)
    ax.axvline(.935, lw=10)
    layout = placement.SceneLayout([scene], fig, 150)
    placement._place_endpoints(layout)
    assert label.xyann == (0, 8)
    boxes = {d: m[label].box.extents.copy() for d, m in layout.marks.items()}
    check = readability._check

    def reject(scenes, fig, moved):
        if fig.dpi == 150 and label.xyann != (0, 8):
            raise PlotFailed("export conflict")
        return check(scenes, fig, moved)

    monkeypatch.setattr(readability, "_check", reject)
    assert not layout.try_move([label], lambda: label.set_position((0, 10)), lambda: label.set_position((0, 8)),
                               lambda view: pytest.fail("the hard check should reject this trial"))
    assert label.xyann == (0, 8) and fig.dpi == 100
    for d in layout.densities:
        assert np.array_equal(layout.marks[d][label].box.extents, boxes[d])
