"""Tick steps and calibration must describe the labels in the saved PNG."""
from unittest.mock import patch

import matplotlib as mpl
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.text import Text

from dscgen import MUTATORS, draw, labels, load, make_plot, pipeline, visibility_raster
from dscgen.generate import target_record


def strip_plot(n, ticks, layout, export):
    cfg = (load().only(["strips", "curve-count", "name-place", "plot-title-visible", "tick-step"])
           .set("base", event="melting", units="C_mW", noise="low", style="printout")
           .set("strips", scales="own scales").set("curve-count", count=n).set("tick-step", ticks=ticks)
           .set("name-place", place="none").set("plot-title-visible", template="none"))
    execute, figure_draw, text_draw = pipeline._draw_execute, Figure.draw, Text.draw
    shown = set()

    def set_export(scene):
        scene.spec.dpi = export
        execute(scene)

    def start_frame(fig, renderer):
        shown.clear()  # only the final draw counts
        return figure_draw(fig, renderer)

    def observe(text, renderer):
        if text.get_visible() and text.get_text():
            shown.add(text)
        return text_draw(text, renderer)

    with (mpl.rc_context({"figure.dpi": layout}), patch.object(pipeline, "_draw_execute", set_export),
          patch.object(Figure, "draw", start_frame), patch.object(Text, "draw", observe)):
        scene = make_plot(cfg, 1753)
    assert scene.curves[0].handle.figure.dpi == layout
    # Match the labels that were drawn by identity, including when old and new ticks have the same location.
    drawn = {c.axes_name: [t.get_loc() for t in c.handle.axes.yaxis.majorTicks if {t.label1, t.label2} & shown]
             for c in scene.curves}
    rows = labels.rows(scene, "x.png", labels.columns(MUTATORS))
    assert scene._visibility_repeated and scene.curves[0].handle.figure.dpi == layout
    return scene, drawn, rows, labels.record(scene, "x.png")


@pytest.mark.parametrize("layout, export, locations", [(100, 150, [-7.5, 0]), (177, 67, [-10])])
def test_strip_steps_at_export_density(layout, export, locations):
    scene, drawn, rows, record = strip_plot(9, [4, 8], layout, export)
    assert drawn["strip 4"] == locations
    for row in rows:
        name = row["axis"]
        ticks = drawn[name]
        step = ticks[1] - ticks[0] if len(ticks) >= 2 else None
        assert scene.geometry["axes"][name]["y_step"] == row["y_step"] == record["geometry"]["axes"][name]["y_step"]
        assert row["y_step"] == step, name


@pytest.mark.parametrize("layout", [246, 62])
def test_cached_ticks_cannot_calibrate_a_strip(layout):
    scene, drawn, rows, record = strip_plot(8, [12, 24], layout, 62)
    if layout == 246:
        assert drawn["strip 2"] == [9] and drawn["strip 3"] == [4.5]
    targets = target_record("x.png", rows)
    events = [e for c in targets["panels"][0]["curves"] for b in c["branches"] for e in b["events"]]
    checked = []
    for row in rows:
        if len(drawn[row["axis"]]) >= 2 or not row["peak_use"]:
            continue
        checked.append(row["curve"])
        assert not row["event_y_use"] and row["event_y_reason"] == "missing_tick_labels"
        private, = record["curves"][row["curve"]]["events"]
        assert private["plot_points"]["peak"][1] == row["event_y"] is not None
        assert private["masks"]["event_y"] == dict(state="review", reason="missing_tick_labels", use=False)
        target, = [e for e in events if e.get("peak") == (row["peak_x"], row["peak_y"])]
        assert "event_y" not in target and target["peak_C"] == row["peak_C"]
    assert checked and (layout != 246 or {6, 7}.issubset(checked))


def test_main_axes_with_zero_or_one_tick_have_no_step():
    fig = Figure()
    ax = fig.subplots()
    ax.set_xticks([])
    ax.set_yticks([.5])
    for geometry in (draw.capture(fig, ax, (640, 480)), draw.axes_geometry(ax)):
        assert geometry["x_step"] is geometry["y_step"] is None


def test_hidden_ticks_and_axes_cannot_calibrate():
    fig = Figure()
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.set_ylabel("Heat (mW)")
    ax.set_yticks([0, 1])
    fig.canvas.draw()

    def scale():
        return visibility_raster._scale(ax.yaxis, "mW", lambda a: a.get_visible() and a.get_text(), ax.yaxis.label)

    assert scale() == ""
    tick = ax.yaxis.get_major_ticks()[0]
    for artist in (tick, tick.label1, ax.yaxis, ax):
        artist.set_visible(False)
        assert scale() == "missing_tick_labels"
        artist.set_visible(True)
    ax.set_axis_off()
    assert scale() == "missing_tick_labels"


def test_geometry_failure_restores_layout_dpi(monkeypatch):
    seen = []

    def fail(fig, ax, size):
        seen.append(fig)
        assert fig.dpi == 150
        raise RuntimeError("geometry measurement")

    monkeypatch.setattr(draw, "capture", fail)
    with mpl.rc_context({"figure.dpi": 117}), pytest.raises(RuntimeError, match="geometry measurement"):
        make_plot(load(), 3)
    fig, = seen
    assert fig.dpi == 117
