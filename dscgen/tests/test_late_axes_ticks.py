"""Axis settings reach real late insets before their tick footprint is measured."""
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from dscgen import MUTATORS, load, make_plot
from dscgen.mutator import Mutator

from .helpers_ticks import axis_state


SETTINGS = {
    "unit-at-end": {}, "y-numbers": {}, "tick-step": {"ticks": [10, 20]},
    "tick-start": {"shift": [0.25]}, "minor-ticks": {"minor": [3, 3]},
    "tick-direction": {"direction": ["in"]}, "tick-sides": {"sides": ["none"]},
    "tick-length": {"length": [6, 6], "minor_share": [0.5, 0.5]},
}


def configured(keys, inset="inset"):
    cfg = load().only([inset, *keys]).set("base", style="plain", noise="low")
    cfg = cfg.set(inset, size=[0.35, 0.35])
    for key in keys:
        cfg = cfg.set(key, **SETTINGS[key])
    return cfg


def check_setting(key, ax, scene, temperature=True):
    x, y = axis_state(ax.xaxis), axis_state(ax.yaxis)
    if key == "unit-at-end":
        if temperature:
            assert ax.get_xlabel() == ""
            assert x["texts"][-1].endswith(" " + scene.units.x_unit)
            assert all(not t.endswith(" " + scene.units.x_unit) for t in x["texts"][:-1])
        else:
            assert ax.get_xlabel()
            assert all(not t.endswith(" " + scene.units.x_unit) for t in x["texts"])
    elif key == "y-numbers":
        assert not any(a or b for a, b in y["numbers_shown"])
        assert not y["offset_shown"]
    elif key == "tick-step":
        for state in (x, y):
            assert 10 <= len(state["locs"]) <= 20
    elif key == "tick-start":
        for state in (x, y):
            locs = np.array(state["locs"])
            step = np.median(np.diff(locs))
            assert np.allclose(locs / step - np.floor(locs / step), 0.25, atol=1e-8)
    elif key == "minor-ticks":
        for state in (x, y):
            minor = np.array(state["minor_locs"])
            assert all(np.sum((minor > a) & (minor < b)) == 3
                       for a, b in zip(state["locs"], state["locs"][1:]))
    elif key == "tick-direction":
        assert set(x["direction"] + y["direction"] + x["minor_direction"] + y["minor_direction"]) == {"in"}
    elif key == "tick-sides":
        assert not any(a or b for state in (x, y) for a, b in state["marks"] + state["minor_marks"])
    elif key == "tick-length":
        assert set(x["length"] + y["length"]) == {6}
        assert set(x["minor_length"] + y["minor_length"]) <= {3}


@pytest.mark.parametrize("inset", ["inset", "inset-other"])
@pytest.mark.parametrize("key", SETTINGS)
def test_each_setting_reaches_the_real_inset(key, inset):
    scene = make_plot(configured([key], inset), 1410004)
    main = scene.curves[0].handle.axes
    (child,) = main.child_axes
    check_setting(key, main, scene)
    check_setting(key, child, scene, temperature=inset == "inset")


@pytest.mark.parametrize("inset", ["inset", "inset-other"])
def test_settings_combine_and_the_measured_inset_footprint_fits(inset):
    scene = make_plot(configured(SETTINGS, inset), 1410004)
    main = scene.curves[0].handle.axes
    (child,) = main.child_axes
    for key in SETTINGS:
        check_setting(key, child, scene, temperature=inset == "inset")
    # Inspect the exported figure's final positions, including tick numbers and the other inset's axis labels.
    renderer = FigureCanvasAgg(main.figure).get_renderer()
    box, frame = child.get_tightbbox(renderer), main.get_window_extent(renderer)
    assert box.x0 >= frame.x0 and box.y0 >= frame.y0
    assert box.x1 <= frame.x1 and box.y1 <= frame.y1
    assert len(scene.runs["tick-start"].values["shift"]) == 4  # one draw per independent x/y axis
    assert len(scene.runs["minor-ticks"].values["minor"]) == 4
    assert len(scene.runs["tick-direction"].values["direction"]) == 4


def test_a_late_twin_keeps_the_shared_step_shift_and_draws(monkeypatch):
    def apply(scene, m):
        def late(scene, fig, axes):
            twin = scene.register_axes("late-twin", axes["main"].twinx())
            twin.set_ylim(-0.02, 0.02)
            scene.configure_axes("late-twin")
        scene.on("draw_curves", lambda scene, fig, axes: scene.on("draw_labels", late))
    maker = Mutator(9198, "test-late-twin", "draw", {}, apply)
    cfg = load()
    monkeypatch.setitem(MUTATORS, maker.key, maker)
    keys = ["tick-step", "tick-start", "minor-ticks", "tick-direction"]
    cfg = cfg.update({"mutators": {maker.key: {"on": True, "p": 1}}}).only([maker.key, *keys])
    for key in keys:
        cfg = cfg.set(key, **SETTINGS[key])
    scene = make_plot(cfg, 1410004)
    main, twin = scene.curves[0].handle.axes.figure.axes
    for ax in (main, twin):
        for key in keys:
            check_setting(key, ax, scene)
    assert main.xaxis.get_major_locator() is twin.xaxis.get_major_locator()
    assert len(scene.runs["tick-start"].values["shift"]) == 3
    assert len(scene.runs["minor-ticks"].values["minor"]) == 3
    assert len(scene.runs["tick-direction"].values["direction"]) == 3
