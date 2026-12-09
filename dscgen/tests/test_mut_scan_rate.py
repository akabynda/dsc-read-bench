"""Item 34, scan-rate."""
import csv

import numpy as np
import pytest

from dscgen import ConfigError, generate, load, make_plot

from .helpers import with_test_mutators
from .test_points import check_scene


def cfg_with(rate, scope=("one for all", "per curve"), *more):
    return load().only(["scan-rate", *more]).set("scan-rate", rate=rate, scope=list(scope))


def test_events_scale_with_the_rate_and_dH_stays():
    cfg = cfg_with([2, 5, 20, 60])
    seen = set()
    for seed in range(12):
        s, base = make_plot(cfg, seed), make_plot(load(), seed)
        (rate,) = s.runs["scan-rate"].values["rate"]
        seen.add(rate)
        c, c0 = s.curves[0], base.curves[0]
        (ev,), (ev0,) = c.events, c0.events
        assert c.rate_K_per_min == rate and ev.height == pytest.approx(ev0.height * rate / 10, rel=1e-12)
        assert np.array_equal(c.noise_values, c0.noise_values)
        assert np.array_equal(c.baseline_at(c.T), c0.baseline_at(c0.T))  # baseline and noise stay
        assert c.clean - c.baseline_at(c.T) == pytest.approx(rate / 10 * (c0.clean - c0.baseline_at(c0.T)),
                                                              rel=1e-9, abs=1e-15)
        for q in ("onset_C", "peak_C", "tg_C", "dH"):  # ΔH = area / rate stays
            assert ev.truth[q] == ev0.truth[q] is None or ev.truth[q] == pytest.approx(ev0.truth[q], rel=1e-9)
    assert seen == {2, 5, 20, 60}


def test_the_title_lists_the_rates():
    assert make_plot(cfg_with([20]), 1).title_text == f"Sample mass {make_plot(load(), 1).mass_mg} mg, heating rate " \
                                                       "20 K/min"
    three = cfg_with([5, 20], ["per curve"], "curve-count").set("curve-count", count=[3, 3])
    titles = set()
    for seed in range(8):
        s = make_plot(three, seed)
        rates = [c.rate_K_per_min for c in s.curves]
        assert rates == s.runs["scan-rate"].values["rate"] and len(rates) == 3
        shown = ", ".join(f"{r:g}" for r in rates) if len(set(rates)) > 1 else f"{rates[0]:g}"
        assert s.title_text.replace("\n", " ").endswith(f"heating rate {shown} K/min")
        titles.add(len(set(rates)) > 1)
    assert titles == {True, False}  # several rates in order, and one number when they are equal
    one = cfg_with([5, 20], ["one for all"], "curve-count").set("curve-count", count=[3, 3])
    for seed in range(4):
        s = make_plot(one, seed)
        (rate,) = s.runs["scan-rate"].values["rate"]
        assert [c.rate_K_per_min for c in s.curves] == [rate] * 3
        assert s.title_text.replace("\n", " ").endswith(f"heating rate {rate:g} K/min")


def test_events_are_lifted_before_the_rate():
    """With rates 1 and 50 the events of two curves differ by 50 times the base ratio: the 1/5 lift does not undo it."""
    cfg = load().only(["curve-count"]).set("curve-count", count=[2, 2])
    rated = cfg.update({"mutators": {"scan-rate": {"on": True, "rate": [1, 50], "scope": ["per curve"]}}})
    n = 0
    for seed in range(8):
        s, s0 = make_plot(rated, seed), make_plot(cfg, seed)
        for c, c0 in zip(s.curves, s0.curves):
            for ev, ev0 in zip(c.events, c0.events):
                assert ev.height == pytest.approx(ev0.height * c.rate_K_per_min / 10, rel=1e-12)
                if ev.drawn and not ev.is_step:
                    assert ev.truth["dH"] == pytest.approx(ev0.truth["dH"], rel=1e-9)
        n += len({c.rate_K_per_min for c in s.curves}) > 1
    assert n


def test_labels(tmp_path):
    cfg = cfg_with([5, 40], ["per curve"], "curve-count")
    out, base = generate(cfg, 8, 700, tmp_path / "set"), generate(cfg.only(["curve-count"]), 8, 700, tmp_path / "b")
    rows = list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))
    rows0 = list(csv.DictReader(open(base / "labels.csv", encoding="utf-8")))
    assert len(rows) == len(rows0)
    for r, r0 in zip(rows, rows0):
        for q in ("dH", "onset_C", "peak_C", "tg_C"):
            assert (r[q] == r0[q] == "") or float(r[q]) == pytest.approx(float(r0[q]), rel=1e-9, abs=1e-9)


def test_limits():
    for bad in ([], [0, 10], [-5], [10, 10.0], [float("inf")], ["fast"], [True]):
        with pytest.raises(ConfigError):
            cfg_with(bad)
    with pytest.raises(ConfigError, match="not among the options"):
        cfg_with([10], ["all"])
    assert load().set("scan-rate", rate=7.5).mutators["scan-rate"]["rate"] == [7.5]


def test_points_on_the_drawn_line():
    cfg = cfg_with([1, 5, 60], ["per curve"], "curve-count").set("base", noise="low").set("curve-count", count=[1, 3])
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(8)) >= 8


def test_other_draws_stay():
    with with_test_mutators() as cfg:
        for seed in range(5):
            a = make_plot(cfg.only(["test-float"]), seed)
            b = make_plot(cfg.only(["test-float", "scan-rate"]), seed)
            assert a.runs["test-float"].values == b.runs["test-float"].values
            assert a.knobs == b.knobs and a.mass_mg == b.mass_mg and a.window.mid == b.window.mid
