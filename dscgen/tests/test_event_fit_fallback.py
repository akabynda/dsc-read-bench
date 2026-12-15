"""Strict event fitting and recovery of a complete drawing with a reported overhang."""
from types import SimpleNamespace

import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from dscgen import PlotFailed, event_layout, inspect_geometry, load
from dscgen.texts import Texts, text_box


@pytest.fixture
def crowded():
    fig = Figure(figsize=(5, 3), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((.1, .2, .8, .6))
    scene = SimpleNamespace(axes={"main": ax}, curves=[], panel=0, runs={},
                            spec=SimpleNamespace(legend=None, dpi=150))
    scene.panels = [scene]
    scene.texts = Texts(scene)
    label = ax.annotate("crystallization", xy=(.5, .99), xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", rotation=90)
    scene.texts.add("event texts", label, curve=2, event=1, branch=1)
    changes = []
    run = SimpleNamespace(settings={"rotation": ["vertical", "horizontal"]}, values={"rotation": ["vertical"]},
                          record=lambda key, value: changes.append((key, value)))
    scene.texts.event_options = [(run, "rotation", [(label, None)])]
    return scene, fig, label, run, changes


def test_strict_failure_restores_drawn_format_and_warned_fit_shortens_it(crowded):
    scene, fig, a, run, changes = crowded
    with pytest.raises(PlotFailed, match="2 allowed formats tried") as exc:
        event_layout.fit_final(scene, fig, scene.axes)
    assert a.get_rotation() == 90 and a.xyann == (0, 4) and not changes
    assert text_box(a, fig.canvas.get_renderer()).y1 > fig.bbox.y1
    scene.layout_warnings = []
    event_layout.fit_final(scene, fig, scene.axes)
    assert scene.layout_warnings == [dict(code="event-fit", panel=0, reason=str(exc.value))]
    assert changes == [("layout_changes", dict(parameter="rotation", drawn="vertical", effective="horizontal"))]
    assert run.values == {"rotation": ["horizontal"]} and a.get_rotation() == 0
    assert a.get_text() == "crystallization" and a.get_visible()
    assert (a.xy, a.xyann, scene.texts.owner_detail(a)) == ((.5, .99), (0, 4), (2, 1, 1))
    assert fig.dpi == 100
    for dpi in (100, 150):
        fig.set_dpi(dpi)
        box = text_box(a, fig.canvas.get_renderer())
        assert a.axes.bbox.y1 < box.y1 < fig.bbox.y1
        assert box.y0 - a.axes.transData.transform(a.xy)[1] == pytest.approx(4 * dpi / 72)


def test_fixed_format_stays_drawn_and_warning_belongs_to_first_panel(crowded):
    scene, fig, a, run, changes = crowded
    first = SimpleNamespace(layout_warnings=[], spec=scene.spec)
    scene.panels, scene.panel = [first, scene], 1
    scene.texts.event_options = []
    a.set_rotation(0)
    event_layout.fit_final(scene, fig, scene.axes)
    warning, = first.layout_warnings
    assert warning["code"] == "event-fit" and warning["panel"] == 1
    assert "1 allowed formats tried" in warning["reason"]
    assert a.get_visible() and a.get_rotation() == 0 and a.xyann == (0, 4)
    assert not changes


def test_slide_framed_table_away_from_event_in_its_own_corner():
    settings = {k: {} for k in ("grid-lines", "event-arrow", "event-letter", "direction-arrow",
                                 "sample-name", "mass-text", "result-block")}
    settings.update({"curve-count": {"count": 2}, "rate-text": {"place": "once in a corner"}})
    cfg = load().only(settings).update({"mutators": settings})
    report = inspect_geometry(cfg, 2621810309)
    assert report["plot_failure"] is None and report["status"] == "ok"
    assert [c["dpi"] for c in report["checks"]] == [100, 150]
    assert all(not c["contacts"] for c in report["checks"])
