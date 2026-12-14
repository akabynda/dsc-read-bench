"""A displaced pixel centre can still belong to a continuous, supported summit."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from dscgen import MUTATORS, labels, load, make_plot, visibility
from dscgen.generate import target_record
from dscgen.visibility_raster import Stroke, stroke


@pytest.mark.parametrize("cut_mass", [False, True])
def test_rotated_summit_independent_of_mass(cut_mass):
    options = {"page-margins": dict(margin=(-.11094001163812166, .39045)), "rotation": dict(angle=13)}
    if cut_mass:
        options["plot-title-visible"] = dict(template="{substance}, {rate} K/min", lines="one")
        options["mass-text"] = dict(form="{m} mg")
    cfg = load().only(options).set("base", event="melting", noise="low", baseline="flat",
                                   style="plain", convention="exo_down", units="C_mW")
    for key, values in options.items():
        cfg = cfg.set(key, **values)
    scene = make_plot(cfg, 105)
    row, = labels.rows(scene, "plot.png", labels.columns(MUTATORS))
    target, = target_record("plot.png", [row])["panels"][0]["curves"][0]["branches"][0]["events"]
    private, = labels.record(scene, "plot.png")["curves"][0]["events"]
    assert target["peak"] == (row["peak_x"], row["peak_y"])
    assert target["peak_C"] == private["truth"]["peak_C"] == pytest.approx(213.17)
    assert target["event_y"] == row["event_y"]
    assert row["dH"] == private["truth"]["dH"] is not None
    assert row["dH_reason"] == ("unverified_mass" if cut_mass else "stroke_present")
    assert ("dH" in target) != cut_mass

    data = stroke(scene, scene.curves[0])
    low, high = 208.88, 217.46
    selected = (low <= data.t) & (data.t <= high)
    # Only the weak projected sample in this sliver disappears. The stroke
    # crosses its column in the source and still touches the next column.
    assert np.unique(data.columns[selected]).size == 75
    assert np.unique(data.columns[selected & data.hit]).size == 74
    assert (data.columns[selected & ~data.hit] == 351).sum() == 1
    center = row["peak_C"]
    point = private["reference"]["points"]["peak"]
    covered = visibility._point(scene, data, dict(point, covered=True), (low, high), "peak", set())
    assert covered["reason"] == "cover_at_target"
    # A single lost pixel within the pen footprint need not erase the summit.
    hits = data.hit.copy()
    at = data.centers[center]
    hits[at[hits[at]][0]] = False
    assert visibility._region(scene, replace(data, hit=hits), low, high, center=center)["use"]
    # Removing a whole row breaks the stroke despite coverage in each bin.
    interrupted = replace(data, hit=data.hit & (data.path // scene.image.size[0] != 618))
    assert np.isin(np.unique(data.columns[selected]), data.columns[interrupted.hit]).all()
    result = visibility._region(scene, interrupted, low, high, center=center)
    assert result["reason"] == "partial_stroke"


@pytest.mark.parametrize("spots", [False, True])
def test_thick_flanks_can_touch_below_a_hidden_summit(spots):
    options = {"peak-width": dict(width=.008), "noise-level": dict(sigma=0),
               "x-margin": dict(margin=.25), "y-margin": dict(margin=3.5),
               "curve-thickness": dict(width=3), "proportions": dict(ratio=.75),
               "rotation": dict(angle=.12), "specks": dict(on=spots, count=12, size=102)}
    cfg = load().only(options).set("base", event="melting", noise="low", baseline="flat",
                                   style="plain", convention="exo_down", units="C_mW")
    for key, values in options.items():
        cfg = cfg.set(key, **values)
    scene = make_plot(cfg, 105)
    row, = labels.rows(scene, "plot.png", labels.columns(MUTATORS))
    data = stroke(scene, scene.curves[0])
    assert not row["peak_covered"] and not row["peak_in_break"]
    assert row["peak_inside_image"] and row["peak_C"] == pytest.approx(182.77)
    band = (182.38 <= data.t) & (data.t <= 183.17)
    assert np.unique(data.columns[band]).size == 4
    assert np.unique(data.columns[band & data.hit]).size == (3 if spots else 4)
    middle = data.centers[row["peak_C"]]
    assert len(middle) and data.hit[middle].any() == (not spots)
    if spots:
        assert row["peak_reason"] == row["peak_C_reason"] == row["event_y_reason"] == "partial_stroke"
        assert not visibility.available_targets(row)
    else:
        assert len(visibility.available_targets(row)) == 8


def edge():
    # Pixel 0 loses its contribution. Pixel 10 comes from the same
    # temperature window, but its final centre falls just outside.
    scene = SimpleNamespace(image=SimpleNamespace(size=(10, 4)), curves=[], runs={})
    path = np.array([0, 10, 11, 12, 13, 14])
    t = np.array([.99, .92, 1.8, 2.7, 3.6, 4.5])
    hit = path != 0
    source = np.stack([np.array([.98, .98, 1.83, 2.71, 3.64, 4.49])] * 2)
    return scene, Stroke(t, t.astype(int), hit, t[hit], (), 1., [], path, source, {2: np.array([2, 3])})


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("reverse", [False, True])
def test_both_window_edges_and_axis_directions(sign, reverse):
    scene, data = edge()
    if reverse:
        data.columns = 4 - data.columns
    data.t *= sign
    data.source_t *= sign
    data.centers = {2 * sign: data.centers[2]}
    low, high = sorted([.96 * sign, 4.6 * sign])
    assert visibility._region(scene, data, low, high, center=2 * sign)["use"]
    assert visibility._region(scene, data, low, high)["reason"] == "partial_stroke"
    assert visibility._region(scene, data, low, high, contact=high)["reason"] == "partial_stroke"
    data.missing = [(sign * .94, sign * .94)]
    assert visibility._region(scene, data, low, high, center=2 * sign)["reason"] == "partial_stroke"


@pytest.mark.parametrize("damage", ["edge", "inside", "detached", "neighbor", "merged", "erased", "one_side", "gap"])
def test_edge_requires_own_uninterrupted_contribution(damage):
    scene, data = edge()
    if damage == "edge":
        data.hit[1] = False
    elif damage == "inside":
        data.hit[3] = False
    elif damage == "detached":
        data.path[1] = 20  # touches only at a corner
    elif damage == "neighbor":
        data.source_t[:, 1] = .94
    elif damage == "merged":
        data.source_t[0, 1] = .94  # resolution loss mixes two source columns
    elif damage == "erased":
        data.source_t[:, 1] = np.nan  # no source or pre-JPEG contribution
    elif damage == "one_side":
        data.source_t[:, 2] = 2.01  # no source support left of the centre in the original window
    else:
        data.missing = [(.93, .95)]
    assert visibility._region(scene, data, .96, 4.6, center=2)["reason"] == "partial_stroke"


def test_original_window_must_resolve_the_center_before_edge_evidence():
    scene, data = edge()

    def check(sample, center=2):
        return visibility._region(scene, sample, .96, 4.6, center=center)["reason"]

    assert check(data, 1.) == "one_sided_stroke"
    assert check(replace(data, pixels_per_C=.2)) == "unresolved_interval"
    assert check(replace(data, hit=data.columns == 2)) == "single_column"
    assert check(replace(data, missing=[(1.95, 2.05)])) == "incomplete_interval"
    erased = replace(data, hit=np.zeros_like(data.hit), changed_t=np.array([]))
    assert check(erased) == "no_local_contribution"
    scene.curves = [SimpleNamespace(lines=[object(), object()])]
    assert check(erased) == "possible_other_trace"
    assert check(replace(erased, changed_t=np.array([2.]))) == "off_stroke_difference"


def test_a_separate_spot_at_the_center_cannot_complete_the_crossing():
    scene, data = edge()
    data.path = np.append(data.path, 32)
    data.columns = np.append(data.columns, 2)
    data.t = np.append(data.t, 2.)
    data.hit = np.append(data.hit, True)
    data.source_t = np.column_stack((data.source_t, [2., 2.]))
    data.centers = {2: np.array([6])}
    assert visibility._region(scene, data, .96, 4.6, center=2)["reason"] == "partial_stroke"
