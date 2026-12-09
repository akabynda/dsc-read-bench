"""What mutators reach: hook points and their arguments, grids, lines, the map into plot units, rates, label plumbing."""
import csv

import matplotlib.pyplot as plt
import numpy as np
import pytest

from dscgen import MUTATORS, generate, make_plot
from dscgen.labels import columns, final_points, rows
from dscgen.scene import BASE_STEP, Window

from .helpers import with_test_mutators


def test_truth_callbacks_get_the_truth_dict():
    with with_test_mutators() as cfg:
        cfg = cfg.set("base", event=["melting"])
        for seed in range(3):
            assert make_plot(cfg.only(["test-truth"]), seed).curves[0].events[0].truth["dH"] == 1.0
            assert make_plot(cfg, seed).curves[0].events[0].truth["dH"] != 1.0


def test_event_drawn_comes_with_a_complete_event_and_its_index():
    with with_test_mutators() as cfg:  # test-per-event asserts rng, drawn and index inside the callback
        cfg = cfg.only(["test-per-event", "test-events"]).set("test-events", k=[4, 5])
        for seed in range(6):
            s = make_plot(cfg, seed)
            for c in s.curves:
                assert [ev.index for ev in c.events] == list(range(len(c.events)))
                # one value per kept event, none from discarded redraws, none in the mutator's own values
                assert all(len(ev.info["test-per-event"]["v"]) == 1 for ev in c.events)
            assert s.runs["test-per-event"].values == {}


def test_a_passed_hook_point_cannot_be_registered():
    with with_test_mutators() as cfg:
        with pytest.raises(RuntimeError, match="'event_drawn' has already passed"):
            make_plot(cfg.only(["test-late"]), 1)


def test_default_shape_can_be_wrapped_and_sign_set():
    with with_test_mutators() as cfg:
        cfg = cfg.set("base", event=["melting"], noise="low")
        base, s = make_plot(cfg, 4).curves[0], make_plot(cfg.only(["test-shape"]), 4).curves[0]
        b, e = base.events[0], s.events[0]
        assert e.sign == -b.sign
        T = s.fine
        assert np.allclose(e.profile(T), -b.sign * b.height * b.shape(T, b) ** 2)
        assert e.truth["peak_C"] == pytest.approx(b.truth["peak_C"], abs=0.02)


def test_recording_grids():
    w = Window(mid=150.0)
    assert np.array_equal(w.grid(), np.round(np.linspace(100, 200, 1001), 1)) and w.fine().size == 10001
    for step in (0.05, 0.37):
        T = Window(mid=150.0, step=step).grid()
        assert np.all(np.diff(T) > 0) and np.allclose(np.diff(T), np.diff(T)[0])  # no duplicates, even spacing
        assert abs(np.diff(T)[0] - step) < step / 100
    assert Window(mid=150.0, step=0.37).fine().size == 10001  # the truth grid does not follow the step
    assert BASE_STEP == 0.1
    with with_test_mutators() as cfg:
        base, s = make_plot(cfg, 3), make_plot(cfg.only(["test-grid"]), 3)
        c = s.curves[0]
        assert c.T.size == c.noisy.size == 271 and c.events[0].truth == base.curves[0].events[0].truth


def test_decoration_lines_and_curve_colors():
    with with_test_mutators() as cfg:
        s = make_plot(cfg.only(["test-decor"]), 2)
        c = s.curves[0]
        assert c.color == make_plot(cfg, 2).curves[0].color  # from its first line, not the magenta second one
        assert s.info["color_at_draw"] == c.color  # known right after plotting
        assert len(s.line_handles) == 3


def test_every_point_goes_through_the_curve_map():
    with with_test_mutators() as cfg:
        cfg = cfg.set("base", event=["melting", "crystallization"])
        for seed in range(3):
            plain, mapped = make_plot(cfg, seed), make_plot(cfg.only(["test-y-map"]), seed)
            a, b = plain.curves[0].events[0].plot_points, mapped.curves[0].events[0].plot_points
            for kind in ("peak", "onset"):
                assert b[kind][0] == a[kind][0] and b[kind][1] == pytest.approx(2 * a[kind][1] + 1)


def test_heating_rate_divides_the_area():
    with with_test_mutators() as cfg:
        cfg = cfg.set("base", event=["melting"])
        for seed in range(3):
            base, s = make_plot(cfg, seed).curves[0].events[0], make_plot(cfg.only(["test-rate"]), seed).curves[0]
            assert s.events[0].truth["dH"] == pytest.approx(base.truth["dH"] / 2, rel=1e-12)
            assert s.events[0].truth["peak_C"] == base.truth["peak_C"]


def test_label_plumbing(tmp_path):
    with with_test_mutators() as cfg:
        cfg = cfg.only(["test-labels", "test-direction", "test-curves", "test-placement"])
        cfg = cfg.set("test-curves", k=[2, 2])
        out = generate(cfg, 4, 10, tmp_path / "a")
        rows = list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))
        assert rows and all(r["t_plot"] == "plot" and r["t_curve"] == f"curve {r['curve']}" for r in rows)
        assert all(r["t_event"] == r["event_number"] for r in rows)
        assert {r["direction"] for r in rows if r["curve"] == "1"} == {"cooling"}
        assert {r["direction"] for r in rows if r["curve"] == "0"} == {"heating"}
        assert {r["layout"] for r in rows} == {"custom"}  # the column names the placement that was used
        out = generate(cfg.set("test-placement", name=["none"]), 2, 10, tmp_path / "b")
        assert {r["layout"] for r in csv.DictReader(open(out / "labels.csv", encoding="utf-8"))} == {""}


def test_names_are_kept_without_a_legend():
    with with_test_mutators() as cfg:
        cfg = cfg.only(["test-curves"]).set("test-curves", k=[3, 3])
        without = [s for s in (make_plot(cfg, seed) for seed in range(10)) if not s.layout["legend"]]
        assert without
        for s in without:
            assert [c.label for c in s.curves] == ["", "", ""] and all(c.name for c in s.curves)


def test_point_flags_follow_the_final_pixels():
    with with_test_mutators() as cfg:
        s = make_plot(cfg, 5)
    pts = final_points(s)
    assert all(b and i for b, i in (v[2:] for v in pts.values()))
    k = next(i for i, name in enumerate(s.points["names"]) if len(name) == 3)  # an event point
    s.image.xy[k] = s.image.xy[s.points["names"].index(("box_tl",))] + (-5.0, 3.0)  # left of the box, in the image
    flags = final_points(s)[s.points["names"][k]][2:]
    assert flags == (False, True)
    s.image.xy = s.image.xy + np.array([0.0, -10_000.0])  # as if a crop removed the top of the image
    assert not any(v[3] for v in final_points(s).values())


def test_a_column_filled_twice_is_an_error():
    with with_test_mutators() as cfg:
        s = make_plot(cfg.only(["test-collide"]), 1)
        with pytest.raises(KeyError, match="'t_both' is filled by both the curve and the event"):
            rows(s, "x.png", columns(MUTATORS))


def test_a_failed_drawing_closes_its_figure():
    before = plt.get_fignums()
    with with_test_mutators() as cfg:
        with pytest.raises(RuntimeError, match="drawing failed"):
            make_plot(cfg.only(["test-draw-error"]), 1)
    assert plt.get_fignums() == before


def test_a_curve_part_tied_to_an_event():
    with with_test_mutators() as cfg:
        cfg = cfg.only(["test-bump", "test-events"]).set("test-events", k=[3, 3]).set("base", event="glass_transition")
        for seed in range(4):
            s = make_plot(cfg, seed)
            for c in s.curves:
                assert len(c.baseline_parts) == 1 + len(c.drawn_events)  # one part per step
                w, r = s.window, s.rules
                for left, right in zip(c.events, c.events[1:]):  # placement counted each part's reach
                    assert left.center + left.reach(w.width, r.reach_level)[1] <= right.center + 1e-9
                for ev in c.drawn_events:  # the truth is the step's alone
                    from dscgen.stages import truth_of
                    assert ev.truth == truth_of(ev, c.fine, c.rate_K_per_min, c.direction)
            assert all(len(ev.info["test-bump"]["size"]) == 1 for c in s.curves for ev in c.events)
