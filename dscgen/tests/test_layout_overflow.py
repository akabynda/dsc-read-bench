"""Exhausted fragment arrows and curve names after the final axes resize."""
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
from matplotlib.figure import Figure

from dscgen import PlotFailed, load, make_plot
from dscgen.draw import event_plot_points
from dscgen.mutators.name_place import ASIDE_PT, GAP_PT, check_fit
from dscgen.texts import is_drawn, text_box


def test_blocked_fragment_keeps_the_event_and_minimises_label_contact():
    keys = "event-number zoom-fragment result-block event-letter sample-name".split()
    cfg = load().only(keys).set("event-number", count=2).set("result-block", form="table")
    with pytest.raises(PlotFailed, match="no clear arrow") as failure:
        make_plot(cfg, 0)
    scene = make_plot(cfg, 0, strict=False)
    assert scene.output and scene.layout_warnings[0] == dict(code="zoom-arrow", panel=0, reason=str(failure.value))
    with pytest.raises(PlotFailed, match="no clear arrow"):
        make_plot(cfg, 0, strict=True)
    values = scene.runs["zoom-fragment"].values
    curve, branch, event = values["event"][0]
    line = scene.curves[curve].lines[branch]
    ev = line.drawn_events[event]
    ax = line.handle.axes
    arrow, = (a for a in ax.texts if getattr(a, "arrow_patch", None) is not None)
    assert arrow.xy == event_plot_points(scene, line, ev)["tg" if ev.is_step else "peak"]
    x0, y0, x1, y1 = values["box"][0]
    start, edge = arrow.xyann
    assert x0 <= start <= x1 and edge in (y0, y1)
    labels = scene.texts.artists("event texts")
    assert len(labels) == 2
    # Render the final labels and every candidate arrow independently at both resolutions.
    starts = [start, arrow.xy[0], *np.linspace(x0, x1, 21)]
    hits = np.zeros(len(starts), int)
    fig = ax.figure
    for dpi in (100, scene.spec.dpi):
        fig.set_dpi(dpi)
        layer = RendererAgg(*fig.bbox.size, dpi)
        for label in labels:
            assert label.get_visible() and is_drawn(label.get_window_extent(layer))
            label.draw(layer)
        ink = np.asarray(layer.buffer_rgba())[:, :, 3] > 0
        for i, x in enumerate(starts):
            layer.clear()
            arrow.xyann = x, edge
            arrow.draw(layer)
            alpha = np.asarray(layer.buffer_rgba())[:, :, 3]
            assert alpha.any()
            hits[i] += np.count_nonzero(alpha[ink])
    assert hits[0] == hits.min() < hits[1]


def test_shorter_leader_ends_at_the_same_curve_and_label_corner():
    keys = "font-weight vertical-line event-word right-scale cooling curve-count name-place name-text".split()
    cfg = load().only(keys).set("curve-count", count=2).set("name-place", place="aside with a line")
    with pytest.raises(PlotFailed, match="inside its frame"):
        make_plot(cfg, 1490440773)
    scene = make_plot(cfg, 1490440773, strict=False)
    assert scene.output and all(w["code"] != "name-frame" for w in scene.layout_warnings)
    name, = scene.texts.artists("curve names", curve=0)
    leader, = (a for a in name.axes.texts if not a.get_text() and getattr(a, "arrow_patch", None) is not None)
    curve = scene.curves[0]
    x, y = name.xy
    assert y == pytest.approx(np.interp(x, curve.x, curve.y_clean))
    assert GAP_PT <= abs(name.xyann[1]) < ASIDE_PT[1]
    assert leader.xy == name.xy and leader.xyann == name.xyann
    fig = name.figure
    FigureCanvasAgg(fig)
    for dpi in (100, scene.spec.dpi):
        fig.set_dpi(dpi)
        renderer = fig.canvas.get_renderer()
        box = text_box(name, renderer)
        assert name.axes.bbox.contains(*box.p0) and name.axes.bbox.contains(*box.p1)
        assert is_drawn(leader.get_window_extent(renderer))


def test_overhang_stays_above_its_own_curve_when_the_other_side_is_occupied():
    keys = ("event-arrow decimal-sign peak-limits area-hatch top-mark font-size line-breaks curve-dash "
            "curve-count name-place name-text").split()
    cfg = load().only(keys).set("curve-count", count=4).set("name-place", place="above")
    for strict in (None, True):
        with pytest.raises(PlotFailed, match="'8 min' cannot be placed inside its frame"):
            make_plot(cfg, 3725606482, strict=strict)
    scene = make_plot(cfg, 3725606482, strict=False)
    warning, = (w for w in scene.layout_warnings if w["code"] == "name-frame")
    assert scene.output and "'8 min'" in warning["reason"]
    assert len(scene.texts.artists("curve names")) == 4
    name, = scene.texts.artists("curve names", curve=0)
    assert name.get_text() == "8 min" and name.get_va() == "bottom"
    fig = name.figure
    FigureCanvasAgg(fig)
    for dpi in (100, scene.spec.dpi):
        fig.set_dpi(dpi)
        box = text_box(name, fig.canvas.get_renderer())
        assert name.axes.bbox.y1 < box.y1 < fig.bbox.y1
        assert box.y0 - name.axes.transData.transform(name.xy)[1] == pytest.approx(GAP_PT * dpi / 72)


@pytest.mark.parametrize("cause", ["clipped", "hidden leader", "detached leader"])
def test_frame_warnings_require_a_complete_visible_label_and_leader(cause):
    fig = Figure(figsize=(3, 2), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    scene = SimpleNamespace(spec=SimpleNamespace(dpi=150), layout_warnings=[], panel=0)
    scene.panels = [scene]
    xy = (.98 if cause == "clipped" else .4, .99)
    args = dict(xy=xy, xytext=(16, 5), textcoords="offset points")
    name = ax.annotate("Curve A", va="bottom", **args)
    line = ax.annotate("", arrowprops={"arrowstyle": "-"}, **args)
    if cause == "hidden leader":
        line.set_visible(False)
    if cause == "detached leader":
        line.xy = (.1, .1)
    with pytest.raises(PlotFailed, match="inside its frame"):
        check_fit(scene, fig, [name], [ax.bbox], leaders=[(name, line)])
    assert not scene.layout_warnings and fig.dpi == 100
