"""Item 45, calculated-curve."""
import numpy as np
import pytest
from matplotlib.colors import to_hex

from dscgen import MUTATORS, ConfigError, load, make_plot
from dscgen.draw import legend_entries
from dscgen.labels import columns, rows

from .helpers import with_test_mutators
from .test_points import check_scene

KEY = "calculated-curve"
KEPT = ("seed", "curve", "branch", "event_number", "n_events", "event", "direction", "onset_C", "peak_C", "dH", "tg_C",
        "event_y", "mass_mg", "color", "label", "noise_sigma", "axis", "panel")


def cfg_with(more=(), **values):
    values = {"height": [0.7, 1.3], "shift": [-0.3, 0.3], **values}
    return load().only([KEY, *more]).set(KEY, **values)


def calculated(s):
    (line,) = [line for line in s.spec.lines if line.curve is None]
    return line


def test_no_rows_and_the_curves_rows_unchanged():
    cols = columns(MUTATORS)
    more = ["event-number", "curve-count"]
    for seed in range(8):
        s = make_plot(cfg_with(more).set("event-number", count=[1, 3]).set("curve-count", count=[1, 3]), seed)
        b = make_plot(load().only(more).set("event-number", count=[1, 3]).set("curve-count", count=[1, 3]), seed)
        got, want = rows(s, "x.png", cols), rows(b, "x.png", cols)
        assert [{k: r[k] for k in KEPT} for r in got] == [{k: r[k] for k in KEPT} for r in want]
        assert len(s.spec.lines) == len(b.spec.lines) + 1 and calculated(s).kw["label"] == "Calculated"


def test_a_noise_free_copy_of_a_random_curve_at_its_height():
    seen = set()
    cfg = cfg_with(["curve-count", "event-number"], height=[1, 1], shift=[0, 0])
    cfg = cfg.set("curve-count", count=[1, 3]).set("event-number", count=[0, 3])
    for seed in range(10):
        s = make_plot(cfg, seed)
        (k,) = s.runs[KEY].values["curve"]
        seen.add(k)
        c, line = s.curves[k], calculated(s)
        assert np.array_equal(line.x, c.x)
        assert np.allclose(line.y, c.y_clean, rtol=1e-12, atol=1e-12 * np.ptp(c.y_clean))  # with its vertical place
        assert to_hex(line.kw["color"]) not in {c.color for c in s.curves}  # a color of its own
        assert line.kw["lw"] == c.line_kw["lw"]
    assert len(seen) > 1


def test_each_event_scaled_by_zeta_and_moved_by_upsilon_widths():
    cfg = cfg_with(height=[0.5, 1.5], shift=[-0.6, 0.6]).set("base", event=["melting", "crystallization"])
    for seed in range(10):
        s = make_plot(cfg, seed)
        (c,) = s.curves
        (ev,) = c.drawn_events
        (zeta,), (upsilon,) = s.runs[KEY].values["height"], s.runs[KEY].values["shift"]
        assert 0.5 <= zeta <= 1.5 and -0.6 <= upsilon <= 0.6
        base = c.y_map(c.baseline_at(c.T))
        mine, own = np.abs(calculated(s).y - base), np.abs(c.y_clean - base)  # the event alone, plot units
        assert mine.max() == pytest.approx(zeta * own.max(), rel=0.01)  # 0.1 K samples of a shifted top
        assert c.T[np.argmax(mine)] - c.T[np.argmax(own)] == pytest.approx(upsilon * ev.p["width_K"], abs=0.11)
    cfg = cfg_with(["event-number"], height=[0.5, 1.5], shift=[-0.6, 0.6]).set("event-number", count=[2, 4])
    for seed in range(4):  # several events: the item's sum, event by event
        s = make_plot(cfg, seed)
        (c,) = s.curves
        v = s.runs[KEY].values
        want = c.baseline_at(c.T) + sum(z * ev.profile(c.T - u * ev.p["width_K"])
                                        for ev, z, u in zip(c.drawn_events, v["height"], v["shift"]))
        assert np.allclose(calculated(s).y, c.y_map(want), rtol=1e-12, atol=1e-12 * np.ptp(c.y_clean))


def test_its_name_is_in_the_legend():
    for seed in range(4):  # one curve: a legend with the calculated curve alone, in a free corner
        s = make_plot(cfg_with(), seed)
        assert legend_entries(s)[1] == ["Calculated"]
        assert s.runs[KEY].values["legend"] == [s.spec.legend["loc"]] and s.spec.legend["loc"] in s.spec.corners_taken
    cfg = cfg_with(["curve-count"]).set("curve-count", count=[3, 3])
    found = 0
    for seed in range(10):
        s = make_plot(cfg, seed)
        if s.layout["legend"]:  # the curves' legend, the calculated curve last
            found += 1
            assert "legend" not in s.runs[KEY].values
            assert legend_entries(s)[1] == [c.name for c in s.curves] + ["Calculated"]
    assert found
    with with_test_mutators() as cfg:  # the names not in a legend: none is added
        s = make_plot(cfg.update({"mutators": {KEY: {"on": True}, "test-names": {"on": True, "place": ["none"]}}}), 1)
        assert s.spec.legend is None and "legend" not in s.runs[KEY].values


def test_points_on_the_drawn_lines():
    cfg = cfg_with(["event-number"]).set("event-number", count=[1, 3]).set("base", noise="low")
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(6)) >= 6


def test_limits():
    for name, bad in (("height", 0), ("height", [-1, 1]), ("shift", [-1, 0]), ("shift", [0, 1]), ("shift", [0.5, 0.2])):
        with pytest.raises(ConfigError):
            cfg_with(**{name: bad})
    cfg_with(height=[0.01, 50], shift=[-0.99, 0.99])


def test_other_draws_stay():
    with with_test_mutators() as cfg:
        for seed in range(5):
            a = make_plot(cfg.only(["test-float"]), seed)
            b = make_plot(cfg.only(["test-float", KEY]), seed)
            assert a.runs["test-float"].values == b.runs["test-float"].values
            assert np.array_equal(a.curves[0].noisy, b.curves[0].noisy) and a.knobs == b.knobs
