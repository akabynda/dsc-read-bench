"""Conditional losses of plots and panels after the per-stream probability draws."""
import csv
import json

import numpy as np
import pytest

from dscgen import PlotFailed, generate, load, make_plot
from dscgen.mutators import event_gap


def _steps():
    # Eight 6 K steps need 48 * atanh(.96) K > 90 K. Without item 7 the minima fit.
    return (load().only(["event-number", "step-width", "event-gap"]).set("base", event="glass_transition")
            .set("event-number", count=8).set("step-width", width=.06, p=.75).set("event-gap", share=1))


def test_real_width_gate_partitions_exports_without_replacing_failed_seeds(tmp_path):
    first = 2
    seeds = range(first, first + 2)
    failed = [s for s in seeds if np.random.default_rng([s, 101, 10]).random() < .75]
    saved = [s for s in seeds if s not in failed]
    assert failed and saved
    out = generate(_steps(), len(seeds), seeds.start, tmp_path / "set")
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert (run["written"], run["failed"], run["n"]) == (len(saved), len(failed), len(seeds))
    with (out / "failed.csv").open(newline="", encoding="utf-8") as file:
        errors = list(csv.DictReader(file))
    assert [int(r["seed"]) for r in errors] == failed
    assert all("event-number.count" in r["reason"] and "minimum widths" in r["reason"] for r in errors)
    plots = [json.loads(s) for s in (out / "plots.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["seed"] for r in plots] == saved
    assert all(r["mutators"]["step-width"] == {"applied": False} for r in plots)
    assert sorted(int(path.stem) for path in out.rglob("*.png")) == saved
    with (out / "labels.csv").open(newline="", encoding="utf-8") as file:
        actual = [(int(r["seed"]), r["path"], int(r["panel"]), r["axis"], int(r["curve"]),
                   int(r["branch"]), int(r["event_number"]), int(r["event_index"])) for r in csv.DictReader(file)]
    assert actual == [(s, f"{s // 1000}/{s}.png", 0, "main", 0, 0, i, i) for s in saved for i in range(8)]


def test_rejected_panel_draws_do_not_leak_into_the_successful_panel():
    cfg = _steps().set("panels", on=True, rows=1, cols=2)
    seed = 108
    assert np.random.default_rng([seed, 101, 10]).random() >= .75
    assert np.random.default_rng([seed, 11, 1, 0, 101, 10]).random() < .75
    assert np.random.default_rng([seed, 11, 1, 1, 101, 10]).random() >= .75
    scene = make_plot(cfg, seed)
    assert [p.attempt for p in scene.panels] == [0, 1]
    for p in scene.panels:
        assert not p.runs["step-width"].applied and "step-width" not in p.applied_keys
        assert p.runs["event-number"].values == {"count": [8]}
        assert len(p.curves[0].drawn_events) == 8
        assert all("step-width" not in ev.info for ev in p.curves[0].events)


def test_one_budget_covers_share_search_and_placement(monkeypatch):
    cfg = (load().only(["event-number", "event-gap", "peak-width"]).set("base", event="melting")
           .set("event-number", count=8).set("peak-width", width=.012).set("event-gap", share=[.995, 1]))
    draws = []
    original = event_gap.redraw_events

    def counted(scene, curve):
        draws.append(curve.index)
        original(scene, curve)

    monkeypatch.setattr(event_gap, "redraw_events", counted)
    monkeypatch.setattr("dscgen.stages.MAX_TRIES", 2)
    # Force just the first order search to fail, then reject all center candidates.
    cap = event_gap.share_cap
    calls = []

    def delayed(*args):
        calls.append(True)
        return None if len(calls) == 1 else cap(*args)

    monkeypatch.setattr(event_gap, "share_cap", delayed)
    monkeypatch.setattr(event_gap, "draw_centers", lambda *args: None)
    with pytest.raises(PlotFailed, match="found no places at least .*in 2 draws"):
        make_plot(cfg, 1)
    assert len(calls) == 2 and draws == [0]
