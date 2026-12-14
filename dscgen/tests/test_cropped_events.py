"""Truth and final coordinates of cropped events, including rotations that expand the canvas."""
import pytest

from dscgen import MUTATORS, labels, load, make_plot


def plot(margin, angle=5, *, convention="exo_down", event="melting", pair=False, extra=None):
    options = {"page-margins": dict(margin=margin)}
    if angle is not None:
        options["rotation"] = dict(angle=angle)
    if not pair:
        options["plot-title-visible"] = dict(template="none")
        options["rate-text"] = dict(place="at each curve", form="K/min")
    options.update(extra or {})
    cfg = load().only(options).set("base", event=event, noise="low", baseline="flat", convention=convention,
                                   units="K_Wg", style="plain")
    for key, values in options.items():
        cfg = cfg.set(key, **values)
    scene = make_plot(cfg, 15)
    rows = labels.rows(scene, "plot.png", labels.columns(MUTATORS))
    events = [ev for panel in scene.panels for c in panel.curves for line in c.lines for ev in line.drawn_events]
    for row, event in zip(rows, events, strict=True):
        center = "tg" if event.is_step else "peak"
        assert row[center + "_C"] == event.truth[center + "_C"] is not None
        assert row["event_y"] == event.plot_points[center][1] and row["dH"] == event.truth["dH"]
        for role in ("start", "end"):
            assert row[role + "_C"] == event.boundary_C[role] is not None
            assert row[role + "_x"] is not None and row[role + "_y"] is not None
    return scene, rows


def top_crop(scene):
    return -round(scene.runs["page-margins"].values["margin"][2] * scene.geometry["size"][1])


@pytest.mark.parametrize("angle", [None, 5])
@pytest.mark.parametrize("margin,top,pair", [
    ([-.062, .046], 39, False),  # complete peak
    ([-.078, .056], 49, False),  # clean peak at y=49.24, noisy trace at y=48.55
    ([-.095, .067], 60, False),  # both lost
    ([-.13, .0894], 82, True),  # items 118 and 116 alone
])
def test_peak_and_noisy_center_before_rotation(margin, top, pair, angle):
    scene, (row,) = plot(margin, angle, pair=pair)
    assert top_crop(scene) == top
    assert row["peak_inside_image"] == (angle is not None or top <= 49)
    assert row["peak_inside_image"] == (0 <= row["peak_x"] < row["img_W"] and 0 <= row["peak_y"] < row["img_H"])
    assert row["peak_C"] == scene.curves[0].drawn_events[0].truth["peak_C"]
    assert row["dH"] == scene.curves[0].drawn_events[0].truth["dH"] is not None


@pytest.mark.parametrize("margin", [[-.13, .0894], [-.233, .155]])
def test_intercepts_inside_expanded_canvas(margin):
    scene, (row,) = plot(margin, 25, convention="exo_up")
    for role in ("start", "end"):
        point = scene.points["xy"][scene.points["names"].index((role, 0, 0))]
        assert point[1] < top_crop(scene) and row[role + "_inside_image"]


def test_cut_contact_with_both_intercepts_still_inside():
    scene, (row,) = plot([-.388, .254], 25)
    assert top_crop(scene) == 245
    assert row["left_inside_image"] and row["right_inside_image"]


def test_step_after_crop_and_rotation():
    _, (row,) = plot([-.13, .0894], 25, event="glass_transition")
    assert row["right_inside_image"] and row["tg_C"] is not None
    assert row["peak_C"] is row["dH"] is None


def test_two_events_on_a_return_branch():
    extra = {"return-loop": {}, "event-number": dict(count=2)}
    _, (a, b, first, second) = plot([-.095, .067], 25, convention="exo_up", extra=extra)
    assert a["branch"] == b["branch"] == 0
    assert first["branch"] == second["branch"] == 1
    assert first["direction"] == second["direction"] == "cooling"
    assert first["left_recording_role"] == second["left_recording_role"] == "end"
    assert first["peak_inside_image"] and first["peak_C"] != second["peak_C"]


def test_crop_only_reaches_the_upper_panel():
    scene, (upper, lower) = plot([-.095, .067], 25, extra={"panels": dict(rows=2, cols=1)})
    y = [s.points["xy"][s.points["names"].index(("peak", 0, 0))][1] for s in scene.panels]
    assert y[0] < top_crop(scene) < y[1]
    assert upper["peak_inside_image"] and lower["peak_inside_image"]


def test_cropped_negative_control():
    cfg = load().only(["event-number", "page-margins", "rotation"]).set("event-number", count=[0, 1])
    scene = make_plot(cfg.set("page-margins", margin=-.03).set("rotation", angle=5), 1)
    assert not labels.rows(scene, "plot.png", labels.columns(MUTATORS))
    assert labels.record(scene, "plot.png")["curves"][0]["n_events"] == 0
