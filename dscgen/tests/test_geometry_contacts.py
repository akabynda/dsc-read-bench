"""Pair policies, raster witnesses and exclusions before export."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.transforms import IdentityTransform

from dscgen import geometry_contacts, inspect_geometry, load, pipeline
from dscgen.scene import Scene


@pytest.fixture
def scene():
    s = Scene(None, 0)
    fig = Figure(figsize=(4.005, 3.005), dpi=100)
    FigureCanvasAgg(fig)
    ax = s.register_axes("main", fig.add_axes((.2, .2, .6, .6)))
    ax.set(xticks=[], yticks=[], xlim=(0, 1), ylim=(0, 1))
    return s


def _report(scene):
    fig = scene.axes["main"].figure
    fig.draw_without_rendering()
    result = geometry_contacts.measure([scene], fig, fig.canvas.get_renderer())
    json.dumps(result, allow_nan=False)
    return result


def _pixels(artist):
    fig = artist.figure
    canvas = RendererAgg(*fig.bbox.size, fig.dpi)
    if isinstance(artist, Text):
        Text.draw(artist, canvas)
    else:
        artist.draw(canvas)
    return np.asarray(canvas.buffer_rgba())[:, :, 3] > 0


def test_oversized_legend_sample_over_panel_letter():
    cfg = (load().only(["name-place", "markers"]).set("name-place", place="legend")
           .set("markers", size=24, shape="square", fill="filled")
           .set("panel-letter", on=True, place="inside upper left", form="(a)"))
    scene = Scene(cfg, 0)
    pipeline._prepare_figure(scene)
    checked = []

    def inspect(scenes, fig, output_dpi):
        label, = scene.texts.artists("corner texts")
        sample, = scene.axes["main"].get_legend().legend_handles
        line = scene.curves[0].handle
        assert sample is not line and sample.get_markersize() == 8
        for dpi in (fig.dpi, output_dpi):
            fig.set_dpi(dpi)
            assert _report(scene)["counts"]["error"] == 0
            sample.set_markersize(24)  # restore only the legend copy
            report = _report(scene)
            contact, = report["contacts"]
            assert contact["rule"] == "text-legend-sample" and contact["severity"] == "error"
            assert report["objects"][contact["a"]]["label"] == label.get_text()
            x, y = contact["point"]
            actual = _pixels(sample) & _pixels(label)
            assert actual[y, x] and contact["pixels"] == actual.sum() > 0
            checked.append(dpi)
            assert line.get_markersize() == sample.get_markersize() == 24
            sample.set_markersize(8)

    scene.spec.inspection = SimpleNamespace(before_readability=lambda scenes: None, measure=inspect)
    pipeline._draw_execute(scene)
    assert scene.png is None and checked == [100, 150]


def test_intersecting_boxes_require_ink_and_backing_counts(scene):
    ax = scene.axes["main"]
    a = ax.text(.4, .5, "A       ")
    b = ax.text(.4, .5, "       B")
    report = _report(scene)
    assert report["counts"]["bbox_candidates"] and not report["contacts"]
    assert not np.any(_pixels(a) & _pixels(b))
    a.set_bbox(dict(boxstyle="square,pad=1", facecolor="white", edgecolor="none"))
    assert np.any(_pixels(a) & _pixels(b))
    contact, = _report(scene)["contacts"]
    assert contact["rule"] == "text-text" and contact["severity"] == "error"


def test_canvas_edge_and_reserved_unframed_field(scene):
    ax = scene.axes["main"]
    ax.plot([.1, .9], [.1, .1], label="sample")
    legend = ax.legend(loc="center", frameon=False, borderpad=1.5)
    assert not _report(scene)["contacts"]
    x, y = legend.get_window_extent().p0
    ax.text(x + 5, y + 5, "x", transform=IdentityTransform(), fontsize=6)
    ax.text(-12, 150, "B", transform=IdentityTransform())
    report = _report(scene)
    edge, field = report["contacts"]
    assert edge["rule"] == "text-edge" and edge["b"] is None and edge["point"][0] < 0
    assert field["rule"] == "text-legend" and report["counts"]["error"] == 2
    legend.legend_handles[0].set_linewidth(50)
    report = _report(scene)
    assert any(c["rule"] == "text-legend-sample" and c["severity"] == "error"
               and report["objects"][c["a"]]["label"] == "sample" for c in report["contacts"])


@pytest.mark.parametrize("place,severity", [("inside", "info"), ("auto", "warning")])
def test_legend_strokes_and_markers(scene, place, severity):
    ax = scene.axes["main"]
    line, = ax.plot([0, .5, 1], [.5] * 3, marker="s", label="sample")
    scene.spec = SimpleNamespace(lines=[SimpleNamespace(curve=0, branch=0)])
    scene.line_handles = [line]
    ax.axvline(.5)
    ax.legend(loc="center")
    scene.runs["legend-place"] = SimpleNamespace(applied=True, values={"place": [place]})
    contacts = _report(scene)["contacts"]
    fields = [c for c in contacts if c["rule"].startswith("legend-")]
    glyphs = [c for c in contacts if c not in fields]
    assert sorted(c["rule"] for c in fields) == ["legend-curve", "legend-line", "legend-marker"]
    assert all(c["severity"] == severity for c in fields)
    assert sorted(c["rule"] for c in glyphs) == ["text-curve", "text-line", "text-marker"]
    assert all(c["severity"] == "info" for c in glyphs)


def test_auto_fallback_reports_ink_on_legend_letters_and_names():
    cfg = (load().only(["curve-count", "strips", "name-place", "x-margin", "legend-place", "legend-frame"])
           .set("curve-count", count=8).set("name-place", place="letters").set("x-margin", margin=.02)
           .set("legend-place", place="auto").set("legend-frame", frame="none"))
    report = inspect_geometry(cfg, 5)
    check, = [c for c in report["checks"] if c["dpi"] == 150]
    objects = check["objects"]
    hits = [c for c in check["contacts"] if c["rule"] == "text-curve"
            and objects[objects[c["a"]]["parent"]]["kind"] == "legend"]
    assert {objects[c["a"]]["label"] for c in hits} == {"c", "3"}
    for hit in hits:
        assert hit["severity"] == "info" and hit["pixels"] > 0
        assert any(c["rule"] == "legend-curve" and c["severity"] == "warning"
                   and c["a"] == objects[hit["a"]]["parent"] and c["b"] == hit["b"] for c in check["contacts"])


def test_inset_contents_and_crossing_stroke(scene):
    inset = scene.add_inset("inset", (.3, .3, .4, .4))
    inset.set(xticks=[], yticks=[], xlim=(0, 1), ylim=(0, 1))
    inset.plot([0, .5, 1], [.2] * 3, marker="s")
    inset.annotate("T", (.4, .4), xytext=(.6, .6), arrowprops={"arrowstyle": "->"})
    assert not _report(scene)["contacts"]
    scene.axes["main"].axhline(.4)
    contact, = _report(scene)["contacts"]
    assert contact["rule"] == "inset-line" and contact["severity"] == "info"


@pytest.mark.parametrize("bottom,x,y", [(40.5, [180.5] * 2, [65, 100]), (41.5, [125, 160], [41.5] * 2)])
def test_inset_half_pixel_boundary_matches_agg(scene, bottom, x, y):
    ax = scene.axes["main"]
    ax.figure.set_size_inches(4, 3)
    ax.set_position((0, 0, 1, 1))
    inset = scene.add_inset("inset", (100.5 / 400, bottom / 300, 80 / 400, 80 / 300))
    inset.set(xticks=[], yticks=[])
    line, = ax.plot(x, y, lw=.3, snap=False, transform=IdentityTransform())
    report = _report(scene)
    actual = _pixels(line) & _pixels(inset.patch)
    assert actual.any()
    contact, = [c for c in report["contacts"] if c["rule"] == "inset-line"]
    col, row = contact["point"]
    assert actual[row, col] and contact["pixels"] == actual.sum()


def test_one_draw_per_candidate_and_no_contact_inside_hollow_marker(scene, monkeypatch):
    ax = scene.axes["main"]
    line, = ax.plot([.2, .5, .8], [.5] * 3, marker="s", ms=24, mfc="none")
    for x in (.2, .5, .8):
        ax.text(x, .5, "H", va="center", ha="center")
    calls = []
    draw = geometry_contacts._draw

    def capture(item, canvas):
        calls.append(item.kind)
        return draw(item, canvas)

    monkeypatch.setattr(geometry_contacts, "_draw", capture)
    contacts = _report(scene)["contacts"]
    assert sorted(calls) == ["line", "marker"]
    assert [c["rule"] for c in contacts] == ["text-line"] * 3
    assert line.get_marker() == "s" and line.get_linestyle() == "-"
