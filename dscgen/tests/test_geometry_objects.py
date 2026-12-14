"""Objects are measured on the live drawing, before saving or resampling it."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
from matplotlib.figure import Figure
from matplotlib.patches import Polygon
from matplotlib.transforms import IdentityTransform

from dscgen import inspect_geometry, load
from dscgen.draw import LineSpec
from dscgen.geometry_contacts import measure
from dscgen.geometry_objects import objects
from dscgen.scene import Curve, Event, Scene


def panel(ax, index=0):
    scene = Scene(None, 0)
    scene.panel = index
    scene.register_axes("main", ax)
    scene.spec = SimpleNamespace(lines=[])
    return scene


def inventory(fig, scenes):
    fig.canvas.draw()
    before = np.asarray(fig.canvas.buffer_rgba()).copy()
    items = objects(scenes, fig, fig.canvas.get_renderer())
    assert [a.id for a in items] == list(range(len(items)))
    json.dumps([a.record(fig.bbox.height) for a in items], allow_nan=False)
    fig.canvas.draw()
    np.testing.assert_array_equal(before, np.asarray(fig.canvas.buffer_rgba()))
    return items


@pytest.mark.parametrize("dpi", [100, 150])
def test_curve_clipping_breaks_markers_and_legend(dpi):
    fig = Figure(figsize=(4, 3), dpi=dpi)
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    s = panel(ax)
    s.applied_keys = ["markers", "legend-frame", "event-word"]
    x, y = [-1, 2, np.nan, 0.3, 0.7, 2], [0.2, 0.2, np.nan, 0.4, 0.4, 1.7]
    h, = ax.plot(x, y, marker="s", ms=8, markevery=[0, 2, 3, 5], label="Alpha")
    s.line_handles = [h]
    s.spec.lines = [LineSpec(3, x, y, {}, branch=1)]
    ax.set(xlim=(0, 1), ylim=(0, 1))
    legend = ax.legend(title="Samples")
    s.texts.own(legend.get_texts()[0], 3, branch=1)
    ax.grid()
    items = inventory(fig, [s])
    line, marker = [o for o in items if o.artist is h]
    assert (line.kind, marker.kind, marker.parent) == ("curve", "marker", line.id)
    assert (line.curve, line.branch, marker.curve, marker.branch) == (3, 1, 3, 1)
    assert marker.keys == ("markers",) and not line.keys
    assert (line.box.x0, line.box.x1) == pytest.approx((ax.bbox.x0, ax.bbox.x1))
    assert line.box.y1 < ax.transData.transform((0, 0.8))[1]
    px, py = ax.transData.transform((0.3, 0.4))
    np.testing.assert_allclose(marker.positions, [[px, py]])
    record = marker.record(fig.bbox.height)
    assert record["positions"][0] == pytest.approx([px, fig.bbox.height - py])
    assert record["size"] == pytest.approx(8 * dpi / 72)
    assert record["box"][1] == pytest.approx(fig.bbox.height - marker.box.y1)
    sample, = [o for o in items if o.kind == "legend-sample"]
    assert sample.legend is legend and items[sample.parent].artist is legend
    assert len(sample.positions) == 1 and (sample.curve, sample.branch) == (3, 1)
    assert {"text", "grid", "spine", "tick"} <= {o.kind for o in items}


def test_panels_strips_hidden_artists_and_empty_annotation():
    fig = Figure(figsize=(6, 3))
    FigureCanvasAgg(fig)
    a, b = fig.subplots(1, 2)
    s, t = panel(a), panel(b, 1)
    strip = s.register_axes("strip 0", a.inset_axes((0, 0, 1, 0.5)))
    inset = t.add_inset("inset", (0.45, 0.45, 0.5, 0.5))
    inset.set_axis_off()
    p = inset.add_patch(Polygon([(0, 0), (0.4, 0.5), (1, 0)], hatch="//", facecolor="none", lw=0))
    label = t.texts.add("event texts", b.text(0.3, 0.2, "Tg", bbox=dict(fc="white")), 1, 2, 1)
    arrow = b.annotate("", (0.2, 0.1), xytext=(0.2, 0.3), arrowprops={"arrowstyle": "->"})
    t.texts.own(arrow, 1, 2, 1)
    strip.plot([0, 1], [1, 0], alpha=0)
    strip.text(0.2, 0.2, "hidden", alpha=0)
    b.annotate("hidden", (2, 2), arrowprops={"arrowstyle": "->"})
    a.inset_axes((0, 0, 1, 1), visible=False).text(0, 0, "hidden")
    b.plot([0.1, np.nan, 0.9], [0.3, np.nan, 0.4])  # no adjacent points
    b.set(xlim=(0, 1), ylim=(0, 1))
    items = inventory(fig, [s, t])
    assert all(o.label != "hidden" and o.kind != "line" for o in items)
    assert len([o for o in items if o.kind == "inset"]) == 1
    by = {o.artist: o for o in items}
    assert by[strip].kind == "axes" and by[inset].kind == "inset"
    assert (by[p].kind, by[p].panel, by[p].axes, by[p].parent) == ("fill", 1, "inset", by[inset].id)
    assert by[label.get_bbox_patch()].parent == by[label].id
    shaft, = [o for o in items if o.kind == "arrow"]
    assert shaft.artist is arrow.arrow_patch and shaft.parent == by[b].id
    assert (shaft.curve, shaft.event, shaft.branch) == (1, 2, 1)


def test_recorded_text_and_distinct_unregistered_insets():
    fig = Figure(figsize=(5, 3))
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    s = panel(ax)
    s.applied_keys = ["panel-letter", "event-word", "name-place", "name-text"]
    s.runs["panel-letter"] = SimpleNamespace(values={"text": ["(z)"]})
    ev = Event({"event": "melting"})
    ev.info["event-word"] = {"text": ["Tm"]}
    c = Curve(0, "", "", events=[ev], name="A")
    s.curves = [c]
    letter = s.texts.add("corner texts", ax.text(0.1, 0.9, "(z)"))
    word = s.texts.add("event texts", ax.text(0.5, 0.9, "Tm"), c, ev)
    name = s.texts.add("curve names", ax.text(0.8, 0.9, "A"), c)
    children = [ax.inset_axes((x, 0.1, 0.35, 0.5)) for x in (0.1, 0.55)]
    for child in children:
        child.set_xlabel("T")
        child.text(0.5, 0.5, "(z)")
    items = inventory(fig, [s])
    by = {o.artist: o for o in items}
    assert by[letter].keys == ("panel-letter",) and by[letter].group == "corner texts"
    assert by[word].keys == ("event-word",) and by[word].group == "event texts"
    assert by[name].keys == ("name-place", "name-text")
    for child in children:
        title = by[child.xaxis.label]
        assert title.parent == by[child].id and title.group == "axis labels"
        assert by[child.texts[0]].parent == by[child].id and not by[child.texts[0]].keys


def test_zoom_copies_and_partial_handles():
    fig = Figure(figsize=(5, 3))
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    s = panel(ax)
    x, y = [0, 1, np.nan, 2, 3], [0, 1, np.nan, 0, 1]
    h, = ax.plot(x, y)
    s.line_handles = [h]
    s.spec.lines = [LineSpec(i, x, y, {}, branch=1) for i in range(2)]
    s.applied_keys = ["inset", "zoom-fragment"]
    s.runs["zoom-fragment"] = SimpleNamespace(values={"event": [[0, 1, 2]]})
    inset = s.add_inset("inset", (0.1, 0.1, 0.3, 0.3))
    repeat, = inset.plot(x, y)
    zoom = s.add_inset("zoom-fragment", (0.6, 0.6, 0.3, 0.3))
    zoom.set_axis_off()
    part, = zoom.plot(x[:2], y[:2])
    factor = s.texts.add("other", zoom.text(0, 0, "×3"), 0, 2)
    by = {o.artist: o for o in inventory(fig, [s])}
    assert (by[repeat].kind, by[repeat].curve, by[repeat].branch) == ("curve", 0, 1)
    for obj in (by[factor], by[part]):
        assert (obj.curve, obj.branch, obj.event, obj.keys) == (0, 1, 2, ("zoom-fragment",))
    # A second owner for identical line data leaves the copy unassigned.
    s.line_handles.extend(ax.plot(x, y))
    copy, = [o for o in inventory(fig, [s]) if o.artist is repeat]
    assert copy.curve is None and copy.keys == ("inset",)


def test_peak_decorations_share_a_chord_and_keep_their_owners():
    keys = ["tangent", "peak-line", "top-mark", "peak-limits", "area-hatch", "vertical-line", "horizontal-line"]
    cfg = (load().only(keys).set("base", event="melting").set("horizontal-line", level="curve start")
           .set("vertical-line", length="edge to edge").set("peak-line", offset=1).set("area-hatch", offset=1))
    checks = inspect_geometry(cfg, 0)["checks"]
    assert [check["dpi"] for check in checks] == [100, 150]
    for check in checks:
        items = [o for o in check["objects"] if o["kind"] in ("line", "marker", "fill")]
        assert {k for o in items for k in o["keys"]} == set(keys)
        assert all((o["curve"], o["branch"]) == (0, 0) for o in items)
        assert all(o["event"] == 0 for o in items if "horizontal-line" not in o["keys"])
        assert [o["kind"] for o in items if "peak-line" in o["keys"]] == ["line"]
        assert [o["kind"] for o in items if "area-hatch" in o["keys"]] == ["fill"]


@pytest.mark.parametrize("key,settings", [
    ("zoom-fragment", dict(arrow="yes", frame="yes")),
    ("inset", dict(arrow="yes")),
    ("name-place", dict(place="aside with a line")),
])
def test_leader_links_to_its_own_inset_or_name(key, settings):
    report = inspect_geometry(load().only(key).set(key, **settings), 0)
    assert len(report["checks"]) == 2
    for check in report["checks"]:
        items = check["objects"]
        arrow, = [o for o in items if o["kind"] == "arrow"]
        parent = items[arrow["parent"]]
        assert arrow["keys"] == [key] and (arrow["curve"], arrow["branch"]) == (0, 0)
        if key == "name-place":
            assert parent["group"] == "curve names" and parent["curve"] == arrow["curve"]
        else:
            assert parent["kind"] == "inset" and parent["axes"] == key and arrow["event"] == 0
        assert not any(c["rule"] == "inset-arrow" for c in check["contacts"])
        if key == "zoom-fragment":
            frame, = [o for o in items if o["kind"] == "frame"]
            assert frame["parent"] == parent["id"] and frame["keys"] == [key]
            assert not any(c["rule"] == "text-frame" for c in check["contacts"])


@pytest.mark.parametrize("shape", ["oval", "rectangle"])
def test_region_owner(shape):
    report = inspect_geometry(load().only("region-mark").set("region-mark", shape=shape), 0)
    frame, = [o for o in report["checks"][0]["objects"] if o["kind"] == "frame"]
    assert frame["keys"] == ["region-mark"] and (frame["curve"], frame["event"], frame["branch"]) == (0, 0, 0)


def test_upright_glyph_overhang_outside_canvas():
    fig = Figure(figsize=(4, 3), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.set_axis_off()
    s = panel(ax)
    label = ax.text(2, 200, "J/g", fontsize=24, transform=IdentityTransform())
    fig.draw_without_rendering()
    report = measure([s], fig, fig.canvas.get_renderer())
    edge, = report["contacts"]
    # Render farther inside the same canvas to see even the pixels lost beyond the edge.
    label.set_x(100)
    canvas = RendererAgg(*fig.bbox.size, fig.dpi)
    label.draw(canvas)
    ink = np.asarray(canvas.buffer_rgba())[:, :, 3]
    x, y = edge["point"]
    assert edge["rule"] == "text-edge" and x < 0 and ink[y, x + 98]
