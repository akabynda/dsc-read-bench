"""The default rules for plots with several curves or events (cnn_reader/gen_multi.py and gen_events.py)."""
import numpy as np
import pytest
from matplotlib.colors import to_hex

from dscgen import PlotFailed, make_plot
from dscgen._bench import render
from dscgen.stages import PALETTE, curve_colors, curve_names, letters, place_side_by_side

from .helpers import with_test_mutators


def several(cfg, curves, events):
    return cfg.only(["test-curves", "test-events"]).set("test-curves", k=curves).set("test-events", k=events)


def test_events_do_not_overlap_and_keep_the_margin():
    with with_test_mutators() as cfg:
        cfg = several(cfg, [1, 3], [2, 5])
        for seed in range(12):
            s = make_plot(cfg, seed)
            w, r = s.window, s.rules
            lo, hi = w.start, w.start + w.width
            for c in s.curves:
                assert c.count == len(c.events)
                reaches = [ev.reach(w.width, r.reach_level) for ev in c.events]
                spans = [(ev.center - a, ev.center + b) for ev, (a, b) in zip(c.events, reaches)]
                assert spans[0][0] >= lo + r.margin_K - 1e-9 and spans[-1][1] <= hi - r.margin_K + 1e-9
                assert all(left[1] <= right[0] + 1e-9 for left, right in zip(spans, spans[1:]))


def test_low_events_are_lifted_to_a_fifth_of_the_highest_drawn():
    with with_test_mutators() as cfg:
        cfg = several(cfg, [2, 3], [0, 3])
        hidden_above = 0
        for seed in range(30):
            s = make_plot(cfg, seed)
            drawn = [ev.height for c in s.curves for ev in c.drawn_events]
            hidden = [ev.height for c in s.curves for ev in c.events if not ev.drawn]
            if not drawn:
                continue
            assert min(drawn + hidden) >= max(drawn) / 5 * (1 - 1e-12)  # all lifted to 1/5 of the highest drawn
            if hidden and max(hidden) > 5 * min(drawn):
                hidden_above += 1  # an event not drawn is higher, yet it did not lift the drawn ones
        assert hidden_above > 0


def test_curves_share_the_window_and_keep_their_truth():
    with with_test_mutators() as cfg:
        s = make_plot(several(cfg, [3, 3], [2, 2]), 7)
        assert len({(c.T[0], c.T[-1], c.T.size) for c in s.curves}) == 1
        for c in s.curves:
            for ev in c.drawn_events:
                t = ev.truth
                top = t["tg_C"] if ev.is_step else t["peak_C"]
                assert c.T[0] < top < c.T[-1]
                if not ev.is_step:  # the top is where this event alone is largest
                    assert abs(t["peak_C"] - ev.center) < 0.05


def test_extra_streams_leave_the_base_event_draws():
    with with_test_mutators() as cfg:
        base = make_plot(cfg, 11)
        multi = make_plot(several(cfg, [3, 3], [3, 3]), 11)
        b, m = base.curves[0].events[0], multi.curves[0].events[0]
        assert m.kind == b.kind
        if m.p["width_K"] == b.p["width_K"]:  # the first draw fitted: the base event's draws are kept
            assert m.p["skew"] == b.p["skew"]
        assert multi.window.mid == base.window.mid
        assert base.knobs == multi.knobs and base.mass_mg == multi.mass_mg


def test_zero_events_leave_a_curve_without_rows():
    with with_test_mutators() as cfg:
        s = make_plot(several(cfg, [1, 1], [0, 0]), 5)
        c = s.curves[0]
        assert c.count == 0 and len(c.events) == 1 and not c.events[0].drawn and c.drawn_events == []
        assert c.noise_sd == c.events[0].p["noise_sd"]  # sizes come from the event not drawn
        assert np.array_equal(c.clean, c.baseline_at(c.T))


def test_colors_and_names_beyond_the_palette():
    rng = np.random.default_rng(0)
    colors = curve_colors("distinct", 10, rng)
    assert len(set(colors[:len(PALETTE)])) == len(PALETTE)
    assert len(colors) == 10 and set(colors) <= {to_hex(c) for c in PALETTE}
    assert curve_names("Sample {}", 5)[3:] == ["Sample D", "Sample E"]
    assert curve_names("Curve {}", 4)[-1] == "Curve 4"
    assert [letters(i) for i in (0, 25, 26, 27, 701, 702)] == ["A", "Z", "AA", "AB", "ZZ", "AAA"]


def test_events_that_do_not_fit_make_the_plot_fail(monkeypatch):
    monkeypatch.setattr("dscgen.stages.MAX_TRIES", 20)  # 12 events never fit; fewer tries keep the test short
    with with_test_mutators() as cfg:
        cfg = several(cfg, [1, 1], [12, 12])
        with pytest.raises(PlotFailed, match="did not fit side by side"):
            make_plot(cfg, 1)


def test_failed_side_by_side_reports_the_smallest_complete_sum(monkeypatch):
    with with_test_mutators() as cfg:
        s = make_plot(several(cfg, [1, 1], [3, 3]), 1)
    s.rules.max_tries = 2
    c = s.curves[0]
    monkeypatch.setattr("dscgen.stages.redraw_events", lambda scene, curve: None)
    # Both draws exceed 90 K after two events. Their complete sums are 150 K and 125 K.
    for ev, spans in zip(c.events, [(50, 60), (45, 50), (55, 15)]):
        ev.reach = lambda span, level, widths=iter(spans): (0, next(widths))
    with pytest.raises(PlotFailed, match=r"90 K available, minimum total reach at 0.02 was 125 K \(draw 2\)"):
        place_side_by_side(s, c)


def test_every_curve_has_its_own_mass():
    with with_test_mutators() as cfg:
        cfg = several(cfg, [3, 3], [1, 1]).set("base", units="C_mW")
        for seed in range(6):
            s = make_plot(cfg, seed)
            masses = [c.mass_mg for c in s.curves]
            assert masses[0] == render.sample_mass_mg(seed) == s.mass_mg
            assert all(3 <= m <= 15 and round(m, 2) == m for m in masses) and len(set(masses)) == 3
            title = f"Sample mass {masses[0]}, {masses[1]}, {masses[2]} mg, heating rate 10 K/min"
            assert s.spec.title.text() == title
            for c in s.curves:  # mW: each curve times its own mass
                sign = 1 if s.units.exo_up else -1
                assert np.allclose(c.y, sign * (c.noisy + c.shift) * c.mass_mg)
        base_title = make_plot(cfg.only([]), 3).title_text
        assert base_title == f"Sample mass {render.sample_mass_mg(3)} mg, heating rate 10 K/min"


def test_a_lone_event_can_be_placed_as_several():
    with with_test_mutators() as cfg:
        cfg = cfg.only(["test-wide-alone"])
        for seed in range(12):
            s = make_plot(cfg, seed)
            w, r = s.window, s.rules
            (ev,) = s.curves[0].events
            left, right = ev.reach(w.width, r.reach_level)
            assert ev.center - left >= w.start + r.margin_K - 1e-9
            assert ev.center + right <= w.start + w.width - r.margin_K + 1e-9
