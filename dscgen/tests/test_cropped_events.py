"""A larger rotated canvas cannot restore a cropped point or an interrupted stroke."""
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.transforms import Bbox, IdentityTransform

from dscgen import MUTATORS, labels, load, make_plot, visibility, visibility_raster
from dscgen.visibility import available_targets

SIDES = {"left", "right", "left_C", "right_C"}
SUMMIT = {"peak", "peak_C", "event_y"}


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
    return scene, labels.rows(scene, "plot.png", labels.columns(MUTATORS))


@pytest.mark.parametrize("angle", [None, 5])
@pytest.mark.parametrize("margin,top,pair", [
    ([-.062, .046], 39, False),  # complete peak
    ([-.078, .056], 49, False),  # clean peak at y=49.24, noisy trace at y=48.55
    ([-.095, .067], 60, False),  # both lost
    ([-.13, .0894], 82, True),  # items 118 and 116 alone
])
def test_peak_and_noisy_center_before_rotation(margin, top, pair, angle):
    scene, (row,) = plot(margin, angle, pair=pair)
    assert scene.image._source_box[1] == top
    assert row["peak_inside_image"] == (angle is not None or top <= 49)
    assert row["peak_inside_image"] == (0 <= row["peak_x"] < row["img_W"] and 0 <= row["peak_y"] < row["img_H"])
    assert row["peak_C"] == scene.curves[0].drawn_events[0].truth["peak_C"]
    assert row["dH"] == scene.curves[0].drawn_events[0].truth["dH"] is not None
    if top == 39:
        assert set(available_targets(row)) == SIDES | SUMMIT | {"dH"}
    else:
        assert set(available_targets(row)) == SIDES
        assert row["dH_reason"] == "incomplete_interval"
        if top == 49:
            assert row["peak_state"] == "review" and row["peak_reason"] == "incomplete_interval"
        else:
            assert row["peak_state"] == "hidden"
            assert row["peak_reason"] == ("outside_source" if angle else "outside_image")


@pytest.mark.parametrize("margin,reason", [
    ([-.13, .0894], "incomplete_peak"),  # both intercepts lost, both slopes intact
    ([-.233, .155], "incomplete_interval"),  # parts of both slopes also lost
])
def test_intercepts_are_separate_from_the_stroke(margin, reason):
    _, (row,) = plot(margin, 25, convention="exo_up")
    assert row["left_inside_image"] and row["right_inside_image"]
    assert row["left_reason"] == row["right_reason"] == "outside_source"
    assert row["dH_reason"] == reason
    assert set(available_targets(row)) == SUMMIT


def test_cut_contact_with_both_intercepts_still_inside():
    scene, (row,) = plot([-.388, .254], 25)
    assert scene.image._source_box[1] == 245
    assert row["left_inside_image"] and row["right_inside_image"]
    assert row["right_reason"] == "missing_tangent_contact"
    assert set(available_targets(row)) == {"left", "left_C"}


def test_only_one_step_level_lost():
    _, (row,) = plot([-.13, .0894], 25, event="glass_transition")
    assert row["right_inside_image"] and row["right_reason"] == "outside_source"
    assert set(available_targets(row)) == {"left", "left_C", "tg", "tg_C", "event_y"}


def test_two_events_on_a_return_branch():
    extra = {"return-loop": {}, "event-number": dict(count=2)}
    _, (a, b, first, second) = plot([-.095, .067], 25, convention="exo_up", extra=extra)
    assert a["peak_use"] and b["peak_use"]
    assert first["branch"] == second["branch"] == 1
    assert first["direction"] == second["direction"] == "cooling"
    assert first["left_recording_role"] == second["left_recording_role"] == "end"
    assert first["peak_inside_image"] and first["peak_reason"] == "outside_source"
    assert set(available_targets(first)) == SIDES
    assert second["peak_use"]


def test_crop_only_reaches_the_upper_panel():
    _, (upper, lower) = plot([-.095, .067], 25, extra={"panels": dict(rows=2, cols=1)})
    assert upper["peak_inside_image"] and upper["peak_reason"] == "outside_source"
    assert set(available_targets(upper)) == SIDES
    assert set(available_targets(lower)) == SIDES | SUMMIT | {"dH"}


def test_cropped_negative_control():
    cfg = load().only(["event-number", "page-margins", "rotation"]).set("event-number", count=[0, 1])
    scene = make_plot(cfg.set("page-margins", margin=-.03).set("rotation", angle=5), 1)
    assert not labels.rows(scene, "plot.png", labels.columns(MUTATORS))
    assert labels.record(scene, "plot.png")["image_route"] == "empty"


def test_half_open_source_box():
    line = SimpleNamespace(index=0, branch=0, drawn_events=[object()])
    names = [(k, 0, 0) for k in ("start", "peak", "end", "onset")]
    xy = np.array([(2, 3), (np.nextafter(8., 0.), np.nextafter(7., 0.)), (8, 4), (5, 7)])
    image = SimpleNamespace(_source_box=(2, 3, 8, 7))
    scene = SimpleNamespace(image=image, points=dict(names=names, xy=xy))
    assert visibility._cropped_points(scene, line, line.drawn_events[0]) == {"end", "onset"}


def source_stroke(x, y, breaks=()):
    ax = SimpleNamespace(bbox=Bbox.from_bounds(0, 0, 10, 10), transData=IdentityTransform())
    root = SimpleNamespace(geometry={"size": (10, 10)}, image=SimpleNamespace(size=(10, 10), _source_box=(2, 3, 8, 7)))
    line = SimpleNamespace(handle=SimpleNamespace(axes=ax), parent=None, info={"line-breaks": {"gaps_C": [breaks]}},
                           T=np.arange(3.), x=np.array(x), y=10 - np.array(y))
    gaps = visibility_raster._missing(root, line, np.eye(3, 2))
    return root, SimpleNamespace(missing=gaps, t=np.arange(9) / 4, columns=np.arange(9),
                                 hit=np.ones(9, bool), pixels_per_C=4.)


def test_source_crossings_are_interpolated_before_projection():
    root, data = source_stroke([1, 5, 9], [5, 5, 5])
    assert sorted((a, b) for a, b in data.missing if a < b) == [(-np.inf, 0.), (0., .25), (1.75, 2.), (2., np.inf)]
    assert visibility._region(root, data, .25, 1.75, contact=.25)["use"]
    assert visibility._region(root, data, .25, 1.75, contact=1.75)["reason"] == "missing_tangent_contact"
    _, edge = source_stroke([3, 5, 7], [7, 7, 7])
    assert (0., 2.) in edge.missing


@pytest.mark.parametrize("middle", [3, 5, 7])
def test_exact_touch_and_empty_open_break(middle):
    root, data = source_stroke([3, 5, 7], [5, middle, 5], breaks=[(1., 1.)])
    assert ((1., 1.) in data.missing) == (middle == 7)
    slope = visibility._region(root, data, 0, 1, contact=1)
    summit = visibility._region(root, data, 0, 2, center=1)
    if middle == 7:  # excluded bottom edge
        assert slope["reason"] == "missing_tangent_contact"
        assert summit["reason"] == "incomplete_interval"
    else:
        assert slope["use"] and summit["use"]
