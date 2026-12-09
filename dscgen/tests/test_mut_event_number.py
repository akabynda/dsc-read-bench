"""Item 1, event-number."""
import csv
import json

import numpy as np
import pytest

from dscgen import ConfigError, generate, load, make_plot

from .helpers import with_test_mutators


def cfg_with(count):
    return load().only(["event-number"]).set("event-number", count=count)


def test_count_one_is_the_base_plot():
    for seed in range(6):
        assert make_plot(cfg_with([1, 1]), seed).output == make_plot(load(), seed).output


def test_counts_are_drawn_per_curve_and_drawn_as_rows(tmp_path):
    with with_test_mutators() as cfg:  # test-curves: 1 to 3 curves
        cfg = cfg.only(["event-number", "test-curves"]).set("event-number", count=[2, 5])
        out = generate(cfg, 12, 100, tmp_path / "set")
    rows = list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))
    for rec in map(json.loads, open(out / "plots.jsonl", encoding="utf-8")):
        counts = rec["mutators"]["event-number"]["count"]
        assert len(counts) == rec["n_curves"] and all(2 <= n <= 5 for n in counts)
        for c, n in zip(rec["curves"], counts):
            assert c["n_events"] == n and len(c["events"]) == n
            centers = [ev["event_C"] for ev in c["events"]]
            assert centers == sorted(centers)  # event_number counts from the left
            mine = [r for r in rows if int(r["seed"]) == rec["seed"] and int(r["curve"]) == c["index"]]
            assert [int(r["event_number"]) for r in mine] == list(range(n))
            assert all(int(r["n_events"]) == n for r in mine)


def test_zero_events_draw_one_for_the_sizes_only(tmp_path):
    cfg = cfg_with([0, 1])
    out = generate(cfg, 16, 200, tmp_path / "set")
    rows = list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))
    records = [json.loads(line) for line in open(out / "plots.jsonl", encoding="utf-8")]
    assert [r["seed"] for r in records] == list(range(200, 216))  # every plot is recorded, with events or not
    empty = [rec["seed"] for rec in records if rec["mutators"]["event-number"]["count"] == [0]]
    assert 3 <= len(empty) <= 13
    assert {int(r["seed"]) for r in rows} == set(range(200, 216)) - set(empty)  # no row for an empty curve
    for rec in records:
        if rec["seed"] in empty:
            (c,) = rec["curves"]
            (ev,) = c["events"]
            assert c["n_events"] == 0 and ev["drawn"] is False and ev["truth"] is None
            assert c["noise_sd"] == ev["noise_sd"]  # noise sized by the event that is not drawn
    for seed in empty[:3]:
        c, b = make_plot(cfg, seed).curves[0], make_plot(load(), seed).curves[0]
        assert np.array_equal(c.clean, b.baseline_at(b.T))  # the base curve without its event
        assert np.array_equal(c.noise_values, b.noise_values)


def test_eight_events_fit():
    # 8, the upper limit: with the base widths the core's 10000 draws fit them nearly always (see the README).
    for seed in range(10):
        assert len(make_plot(cfg_with([8, 8]), seed).curves[0].drawn_events) == 8


def test_limits():
    with pytest.raises(ConfigError, match="B = 0 must be at least 1"):
        load().set("event-number", count=0)
    with pytest.raises(ConfigError, match="B = 9 is above the limit"):
        cfg_with([0, 9])
    with pytest.raises(ConfigError, match="below the limit"):
        cfg_with([-1, 2])
    with pytest.raises(ConfigError, match="A = 4 > B = 2"):
        cfg_with([4, 2])


def test_other_draws_stay():
    with with_test_mutators() as cfg:
        for seed in range(5):
            a = make_plot(cfg.only(["test-float"]), seed)
            b = make_plot(cfg.only(["test-float", "event-number"]), seed)
            assert a.runs["test-float"].values == b.runs["test-float"].values
            assert a.knobs == b.knobs and a.mass_mg == b.mass_mg and a.window.mid == b.window.mid
