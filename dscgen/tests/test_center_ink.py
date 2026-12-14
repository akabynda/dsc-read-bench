"""Ink on both flanks may survive while an image effect erases the measured centre."""
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.transforms import IdentityTransform

from dscgen import MUTATORS, labels, load, make_plot, visibility, visibility_raster


def narrow(event="melting"):
    options = {"peak-width": dict(width=.008), "x-margin": dict(margin=.25),
               "y-margin": dict(margin=3.5), "proportions": dict(ratio=.75),
               "specks": dict(count=12, size=102)}
    cfg = load().only(options).set("base", event=event, noise="low", baseline="flat",
                                   style="plain", convention="exo_down", units="C_mW")
    for key, values in options.items():
        cfg = cfg.set(key, **values)
    return cfg


def narrow_step():
    cfg = narrow("glass_transition").set("step-width", on=True, width=.008)
    cfg = cfg.set("curve-thickness", on=True, width=3).set("noise-level", on=True, sigma=0)
    return cfg.set("rotation", on=True, angle=.11).set("specks", count=115, size=21)


def measure(cfg):
    scene = make_plot(cfg, 105)
    name = "plot" + scene.image.ext
    row, = labels.rows(scene, name, labels.columns(MUTATORS))
    return scene, row, visibility_raster.stroke(scene, scene.curves[0])


@pytest.mark.parametrize("kind", ["peak", "tg"])
@pytest.mark.parametrize("jpeg", [False, True])
def test_flanks_in_every_column_do_not_substitute_for_an_erased_center(kind, jpeg):
    cfg = narrow_step() if kind == "tg" else narrow()
    scene, row, data = measure(cfg.set("jpeg", on=jpeg, quality=65))
    private, = labels.record(scene, "plot" + scene.image.ext)["curves"][0]["events"]
    line, = scene.curves
    event, = line.drawn_events
    low, high = visibility._windows(line, event, private["reference"]["points"])[kind]
    band = (low <= data.t) & (data.t <= high)
    assert np.unique(data.columns[band]).size == (4 if kind == "tg" else 3)
    assert np.array_equal(np.unique(data.columns[band]), np.unique(data.columns[band & data.hit]))
    center = row[kind + "_C"]
    assert center == private["truth"][kind + "_C"] is not None
    assert row["event_y"] == private["reference"]["points"][kind]["plot_xy"][1]
    assert not row[kind + "_covered"] and not row[kind + "_in_break"]
    at = data.centers[center]
    assert len(at) and not (data.hit[at] & np.isfinite(data.source_t[0, at])).any()
    if jpeg and kind == "tg":
        assert data.hit[at].any()  # JPEG spread reaches the erased centre.
    for key in (kind, kind + "_C", "event_y"):
        assert row[key + "_reason"] == "missing_center_stroke"
        assert row[key + "_state"] == "review" and not row[key + "_use"]
    expected = {"left", "right", "left_C", "right_C"} if kind == "tg" else set()
    assert set(visibility.available_targets(row)) == expected
    assert row["dH_reason"] == ("not_applicable" if kind == "tg" else "incomplete_peak")


@pytest.mark.parametrize("spots", [False, True])
@pytest.mark.parametrize("jpeg", [False, True])
def test_restored_step_can_lose_both_sides_of_the_center_within_one_bin(spots, jpeg):
    cfg = narrow_step().set("curve-thickness", width=.4).set("dpi", on=True, factor=1.57, size="restored")
    cfg = cfg.set("specks", on=spots).set("jpeg", on=jpeg, quality=95)
    _, row, data = measure(cfg)
    t = row["tg_C"]
    at = data.centers[t]
    assert len(at) == 4 and np.unique(data.columns[at]).size == 1
    assert data.t[at].min() < t < data.t[at].max()
    direct = data.hit[at] & np.isfinite(data.source_t[0, at])
    assert direct.sum() == (0 if spots else 4)
    assert row["tg_reason"] == ("missing_center_stroke" if spots else "stroke_present")
    assert set(visibility.available_targets(row)) == (set() if spots else {"tg", "tg_C", "event_y"})


@pytest.mark.parametrize("size, reason", [(3, "stroke_present"), (93, "missing_center_stroke"),
                                         (104, "missing_center_stroke"), (105, "partial_stroke")])
def test_unchanged_or_already_incomplete_stroke_needs_no_local_replay(size, reason):
    _, row, data = measure(narrow().set("specks", size=size))
    assert row["peak_reason"] == reason
    assert bool(data.center_checks) == (reason == "missing_center_stroke")


@pytest.mark.parametrize("width, cells", [(3, 45), (.1, 1)])
def test_losing_one_pixel_at_the_peak_keeps_the_other_contributions(width, cells):
    cfg = narrow().set("noise-level", on=True, sigma=0).set("curve-thickness", on=True, width=width)
    cfg = cfg.set("x-margin", margin=.2075882923525064).set("y-margin", margin=.6215642817642699)
    _, row, data = measure(cfg.set("specks", count=29, size=1))
    at = data.centers[row["peak_C"]]
    assert len(at) == cells and data.hit[at].sum() == cells - 1
    assert {"peak", "peak_C", "event_y"} <= visibility.available_targets(row).keys()
    assert not data.center_checks


@pytest.mark.parametrize("width, cells", [(.4, 2), (.1, 1)])
def test_an_erased_vertical_step_within_one_column(width, cells):
    cfg = narrow_step().set("curve-thickness", width=width).set("dpi", on=True, factor=1.57, size="restored")
    _, row, data = measure(cfg.set("x-margin", margin=.2468218930291681))
    t = row["tg_C"]
    at = data.centers[t]
    assert len(at) == cells and (data.t[at] < t).all()
    assert len(data.probes[t][3]) == 3 and not data.hit[data.probes[t][3]].any()
    assert row["tg_reason"] == "missing_center_stroke"


@pytest.mark.parametrize("size, erased", [(19, False), (20, True)])
def test_displaced_ink_can_survive_outside_every_projected_cell(size, erased):
    cfg = narrow_step().set("curve-thickness", width=.4).set("dpi", on=True, factor=1.57, size="restored")
    _, row, data = measure(cfg.set("specks", size=size))
    t = row["tg_C"]
    assert not data.hit[data.probes[t][3]].any()
    assert data.center_checks[t] is erased and row["tg_use"] != erased


@pytest.mark.parametrize("count", [1315, 2601])
def test_pixels_across_the_pen_do_not_replace_neighbours_along_the_line(count):
    cfg = narrow_step().set("curve-thickness", width=.1).set("rotation", on=False)
    _, row, data = measure(cfg.set("x-margin", margin=.2495).set("specks", count=count, size=2))
    t = row["tg_C"]
    at = data.centers[t]
    assert len(at) == 2 and not data.hit[at].any()
    assert data.hit[data.probes[t][3]].sum() == 1
    assert row["tg_use"]


def test_exact_crossings_and_tangent_touches():
    next_cell = visibility_raster._next_cell
    p = np.array([2.5, 3.5, 10.])
    # A corner crossing changes both coordinates. A mere touch changes neither.
    cell, t = next_cell(p, np.array([[4.5, 5.5, 14.]]))
    assert tuple(cell) == (3, 4) and t == 11.
    cell, t = next_cell(p, np.array([[3., 3.5, 9.], [2.5, 1.5, 7.]]))
    assert tuple(cell) == (2, 2) and t == 8.5
    assert next_cell(p, np.array([[3., 3.5, 9.]])) is None
    assert next_cell(p, np.array([[np.nan, 3.5, 9.], [2.5, 1.5, 7.]])) is None


def test_missing_neighbour_merged_projection_and_interrupted_arc():
    root = SimpleNamespace(spec=SimpleNamespace(dpi=144), geometry={"size": (5, 5)})
    handle = SimpleNamespace(axes=SimpleNamespace(transData=IdentityTransform()), get_linewidth=lambda: .4)
    event = SimpleNamespace(truth={"tg_C": 1.}, is_step=True)
    line = SimpleNamespace(handle=handle, T=np.arange(3.), x=np.full(3, 2.5), y=np.array([.5, 2.5, 4.5]),
                           drawn_events=[event])

    def probes(rows, index):
        x, y = np.full(3, 2), np.array(rows)
        return visibility_raster._centers(root, line, x, y, np.array(index), np.zeros((3, 3)))[1]

    assert not probes([2, 3, 4], [0, 1, 2])  # cannot skip the missing first neighbour at y=1
    data = SimpleNamespace(probes=probes([1, 2, 3], [0, 0, 0]), center_checks={}, missing=[])
    assert not visibility_raster.center_erased(None, data, 1.)
    data.probes = probes([1, 2, 3], [0, 1, 2])
    assert data.probes[1.][-1] == (.75, 1.25)
    for gap in [(.8, .9), (1.1, 1.2), (.75, .75)]:
        data.missing = [gap]
        assert not visibility_raster.center_erased(None, data, 1.)


def test_a_natural_dash_gap_is_not_erased_ink():
    cfg = narrow().set("specks", on=False).set("curve-dash", on=True, line="dashed")
    cfg = cfg.set("rotation", on=True, angle=.11).set("curve-thickness", on=True, width=2.21)
    _, row, data = measure(cfg)
    assert not data.centers[row["peak_C"]].size
    assert len(visibility.available_targets(row)) == 8
    assert not data.center_checks


def test_failed_local_replay_is_uncertain_and_cached(monkeypatch):
    calls = []

    def failed(*args):
        calls.append(True)
        return None

    monkeypatch.setattr(visibility_raster, "_patch_changed", failed)
    scene, row, data = measure(narrow())
    assert row["peak_state"] == "review" and row["peak_reason"] == "unverified_replay"
    assert visibility_raster.center_erased(scene, data, row["peak_C"]) is None
    assert len(calls) == 1
