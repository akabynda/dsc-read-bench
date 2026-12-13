"""Event label measurements during one search for a clear inset corner."""
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from dscgen import event_layout, zooms
from dscgen.texts import Texts


@pytest.fixture
def event_label(monkeypatch):
    fig = Figure(figsize=(5, 4), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    scene = SimpleNamespace(axes={"main": ax}, spec=SimpleNamespace(dpi=150), runs={}, line_handles=[])
    scene.panels = [scene]
    scene.texts = Texts(scene)
    scene.texts.event_options = []
    label = ax.annotate("Tm", (0.18, 0.8), xytext=(0, 4), textcoords="offset points", va="bottom")
    scene.texts.add("event texts", label)
    measure, fits = event_layout._boxes, event_layout._fits
    measurements, checks = [], []

    def count(*args):
        measurements.append(label.xyann)
        return measure(*args)

    def check(boxes, *args):
        np.testing.assert_array_equal(boxes, measure(fig, scene.spec.dpi, [label]))
        checks.append(boxes.copy())
        return fits(boxes, *args)

    monkeypatch.setattr(event_layout, "_boxes", count)
    monkeypatch.setattr(event_layout, "_fits", check)
    return scene, label, measurements, checks


@pytest.mark.parametrize("dpi", [100, 150])
def test_reuse_between_corners_ends_before_next_search(event_label, dpi):
    scene, label, measurements, checks = event_label
    scene.spec.dpi = dpi
    # A failed placement subtracts this shift from the working boxes.
    scene.texts._event_shifts[label] = 2
    inset = label.axes.inset_axes((0, 0, 0.3, 0.3))
    inset.set_axis_off()
    grid = np.zeros((zooms.CELLS, zooms.CELLS), bool)
    corners = ("upper left", "upper right")
    densities = list(dict.fromkeys((dpi, label.figure.dpi)))
    for size in (10, 16):
        scene.texts.style("event texts", fontsize=size)
        chosen = zooms._find_corner(scene, inset, 0.3, grid, corners, corners, [], densities, {})
        assert chosen[3] == "upper right"
    assert len(measurements) == 2 and len(checks) == 4
    assert not np.array_equal(checks[0], checks[2])


def test_changed_formats_and_offsets_are_measured_again(event_label):
    scene, label, measurements, checks = event_label
    measured = {}
    for text, turn, offset, dpi in [("Tm", 0, 4, 150), ("Tc", 0, 4, 150), ("Tc", 90, 4, 150),
                                    ("Tc", 90, 8, 150), ("Tc", 90, 8, 200)]:
        label.set_text(text)
        label.set_rotation(turn)
        label.xyann = 0, offset
        scene.spec.dpi = dpi
        assert event_layout.fit_formats(scene, label.figure, [], measured=measured) is None
    assert len(measurements) == len(checks) == 5

    # Repeating the same move must still measure the result independently both times.
    wall = checks[-1][0]
    for _ in range(2):
        label.xyann = 0, 8
        scene.texts._event_shifts.clear()
        assert event_layout.fit_formats(scene, label.figure, [wall], measured=measured) is None
        assert label.xyann[1] > 8
    assert len(measurements) == 7 and len(checks) == 9
