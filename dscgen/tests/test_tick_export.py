"""Tick steps and calibration must describe the labels in the saved PNG."""
from unittest.mock import patch

import matplotlib as mpl
import pytest
from matplotlib.figure import Figure
from matplotlib.text import Text

from dscgen import MUTATORS, draw, labels, load, make_plot, pipeline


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
    assert scene.curves[0].handle.figure.dpi == layout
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
def test_sparse_ticks_leave_step_empty_and_preserve_ordinates(layout):
    scene, drawn, rows, record = strip_plot(8, [12, 24], layout, 62)
    if layout == 246:
        assert drawn["strip 2"] == [9] and drawn["strip 3"] == [4.5]
    checked = []
    for row in rows:
        if len(drawn[row["axis"]]) >= 2:
            continue
        checked.append(row["curve"])
        assert row["y_step"] is None
        event, = record["curves"][row["curve"]]["events"]
        assert event["plot_points"]["peak"][1] == row["event_y"] is not None
        assert row["dH"] == event["truth"]["dH"] is not None
    assert checked and (layout != 246 or {6, 7}.issubset(checked))


def test_main_axes_with_zero_or_one_tick_have_no_step():
    fig = Figure()
    ax = fig.subplots()
    ax.set_xticks([])
    ax.set_yticks([.5])
    for geometry in (draw.capture(fig, ax, (640, 480)), draw.axes_geometry(ax)):
        assert geometry["x_step"] is geometry["y_step"] is None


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
