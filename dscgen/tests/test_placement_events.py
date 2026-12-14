"""Event stacks on the finished canvas, after the initial readability pass."""
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
from matplotlib.figure import Figure

from dscgen import PlotFailed, inspect_geometry, load, readability
from dscgen.placement import SceneLayout
from dscgen.placement_events import place_events
from dscgen.texts import STACK_GAP_PT, Texts, text_box


@pytest.mark.parametrize("seed", [0, 5])
def test_temperature_and_heat_clear_the_curve_at_both_densities(seed):
    cfg = (load().only(["event-number", "event-temperature", "event-heat", "peak-limits"])
           .set("event-number", count=2))
    report = inspect_geometry(cfg, seed)
    assert report["status"] == "ok" and len(report["checks"]) == 2
    for check in report["checks"]:
        events = {o["id"] for o in check["objects"] if o["group"] == "event texts"}
        assert events and not any(c["a"] in events for c in check["contacts"])


def _drawing(sign):
    fig = Figure(figsize=(4.005, 3.005), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((.1, .1, .8, .8))
    ax.set(xlim=(0, 1), ylim=(0, 1) if sign > 0 else (1, 0), xticks=[], yticks=[])
    scene = SimpleNamespace(axes={"main": ax}, panel=1)
    scene.texts = Texts(scene)
    scene.texts.event_anchors = {0: 0}
    point = (.5, .5)
    arrow = ax.annotate("", point, xytext=(0, sign * 10), textcoords="offset points",
                        arrowprops={"arrowstyle": "->", "shrinkA": 0, "shrinkB": 2})
    scene.texts.own(arrow, 0, 0, 1)
    labels = []
    for word, offset in (("235.5", 14), ("47 J/g", 28)):
        a = ax.annotate(word, point, xytext=(0, sign * offset), textcoords="offset points",
                        ha="center", va="bottom" if sign > 0 else "top")
        labels.append(scene.texts.add("event texts", a, 0, 0, 1))
    line = ax.axhline(.6, linewidth=2)
    return scene, fig, labels, arrow, line


def _ink(artist):
    fig = artist.figure
    renderer = RendererAgg(*fig.bbox.size, fig.dpi)
    artist.draw(renderer)
    return np.asarray(renderer.buffer_rgba())[:, :, 3] > 0


@pytest.mark.parametrize("sign", [1, -1])
def test_vertical_stack_keeps_the_branch_and_fixed_arrow(sign):
    scene, fig, labels, arrow, line = _drawing(sign)
    assert np.any(_ink(line) & _ink(labels[0]))
    layout = SceneLayout([scene], fig, 175)
    place_events(layout)
    assert fig.dpi == 100
    assert arrow.xy == (.5, .5) and arrow.xyann == (0, 10 * sign)
    first, second = labels
    shift = scene.texts._event_shifts[first]
    assert shift * sign > 0 and scene.texts._event_shifts[second] == shift
    for a in labels:
        assert scene.texts.owner_detail(a) == (0, 0, 1) and a.xy == arrow.xy and a.xyann[0] == 0
    for dpi in layout.densities:
        fig.set_dpi(dpi)
        r = fig.canvas.get_renderer()
        inner, outer = (text_box(a, r) for a in labels)
        assert max(outer.y0 - inner.y1, inner.y0 - outer.y1) >= STACK_GAP_PT * dpi / 72
        assert not ((_ink(line) | _ink(arrow)) & (_ink(first) | _ink(second))).any()


def test_export_failure_rolls_back_the_whole_stack(monkeypatch):
    scene, fig, labels, _, _ = _drawing(1)
    layout = SceneLayout([scene], fig, 150)
    previous = {a: a.xyann for a in labels}
    original, attempts = readability._check, []

    def reject(scenes, fig, moved):
        if fig.dpi == 150 and any(a.xyann != pos for a, pos in previous.items()):
            attempts.append(True)
            raise PlotFailed("export conflict")
        return original(scenes, fig, moved)

    monkeypatch.setattr(readability, "_check", reject)
    place_events(layout)
    assert attempts and fig.dpi == 100
    assert {a: a.xyann for a in labels} == previous and not scene.texts._event_shifts
