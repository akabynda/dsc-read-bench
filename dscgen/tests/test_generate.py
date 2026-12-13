"""generate(): files, records, skipped plots, atomic writes, the same result with any number of workers."""
import csv
import json
from importlib import import_module
from multiprocessing.pool import ThreadPool

import pytest

from dscgen import MUTATORS, PlotFailed, generate, load
from dscgen.chain import ordered_keys
from dscgen.config import read_yaml
from dscgen.generate import target_record
from dscgen.labels import columns
from dscgen.visibility import TARGETS, available_targets

from .helpers import with_test_mutators

ROUTES = ("refusal", "review", "empty")
FILES = ["config.yaml", "empty.txt", "failed.csv", "labels.csv", "plots.jsonl", "refusal.txt",
         "review.txt", "run.json", "targets.jsonl"]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def run_info(out):
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert sum(run["image_routes"].values()) + run["failed"] == run["n"]
    return run


def test_outputs(tmp_path):
    out = generate(load(), 5, 2000, tmp_path / "set")
    assert sorted(p.name for p in out.iterdir()) == ["2", *FILES]
    assert sorted(p.name for p in (out / "2").iterdir()) == [f"{s}.png" for s in range(2000, 2005)]
    rows = read_csv(out / "labels.csv")
    assert list(rows[0]) == columns(MUTATORS) and len(rows) == 5
    assert read_csv(out / "failed.csv") == []
    records = read_jsonl(out / "plots.jsonl")
    assert [r["seed"] for r in records] == list(range(2000, 2005))
    exported = read_jsonl(out / "targets.jsonl")
    for rec, row, target in zip(records, rows, exported, strict=True):
        branch = {"events": [json.loads(json.dumps(available_targets(row)))]}
        assert target == {"path": rec["path"], "panels": [{"curves": [{"branches": [branch]}]}]}
        truth = rec["curves"][0]["events"][0]["truth"]
        assert [truth[k] for k in ("onset_C", "peak_C", "dH", "tg_C")] == [
            float(row[k]) if row[k] else None for k in ("onset_C", "peak_C", "dH", "tg_C")]
        assert row["direction"] == "heating" and row["W"] == row["img_W"]
        kind = "tg" if row["tg_C"] else "peak"
        assert row[f"{kind}_inside_box"] == row[f"{kind}_inside_image"] == "True"
        assert row["box_br_inside_box"] == row["box_br_inside_image"] == "True"
        names = {p["name"] for p in rec["points"]}
        assert {"box_tl", f"{kind}_0_0"} <= names
    assert read_yaml(out / "config.yaml") == load().to_dict()
    run = run_info(out)
    assert run["n"] == 5 and run["first_seed"] == 2000 and run["versions"]["numpy"]
    assert run["ordered_keys"] == list(ordered_keys(MUTATORS)) and run["mutators_on"] == []
    assert run["image_routes"] == {"numeric": 5, "refusal": 0, "review": 0, "empty": 0}
    assert all((out / f"{route}.txt").read_bytes() == b"" for route in ROUTES)
    assert not list(out.rglob("*.tmp"))


@pytest.mark.parametrize("route,seed", [("refusal", 6686), ("review", 174), ("empty", 1)])
def test_non_numeric_images_have_exclusive_path_lists(tmp_path, route, seed):
    cfg = (load().only(["event-number"]).set("event-number", count=[0, 1]) if route == "empty"
           else load().only(["dpi", "two-color"]))
    out = generate(cfg, 1, seed, tmp_path / "set")
    rec, = read_jsonl(out / "plots.jsonl")
    assert rec["image_route"] == route
    assert list(out.rglob("*.png")) == [out / rec["path"]]
    for name in ROUTES:
        paths = (out / f"{name}.txt").read_text(encoding="utf-8").splitlines()
        assert paths == ([rec["path"]] if name == route else [])
    assert run_info(out)["image_routes"][route] == 1
    assert not read_jsonl(out / "targets.jsonl") and not read_csv(out / "failed.csv")
    rows = read_csv(out / "labels.csv")
    assert target_record(rec["path"], rows) is None
    if route == "empty":
        assert not rows
    else:
        assert float(rows[0]["peak_C"]) == rec["curves"][0]["events"][0]["truth"]["peak_C"]


def test_anonymous_groups_ignore_missing_events_and_recording_order():
    hidden = dict(panel=9, curve=6, branch=3, event_number=4, n_events=7, direction="cooling", event="melting",
                  peak_C=432., left_recording_role="end", **{k + "_state": "hidden" for k in TARGETS})
    a = dict(hidden, peak_state="visible", peak_use=True, peak_x=10., peak_y=15.)
    b = dict(hidden, right_C_state="visible", right_C_use=True, right_C=0.)
    rows = [hidden, a, b, dict(a, branch=4), dict(b, curve=8), dict(a, panel=12)]
    projection = target_record("img.png", rows)
    assert projection == target_record("img.png", reversed(rows[1:]))
    assert projection == target_record("img.png", [dict(r, panel=20 - r["panel"], branch=10 - r["branch"],
                                                       peak_C=789., direction="heating") for r in rows])
    peak, right = {"peak": (10., 15.)}, {"right_C": 0.}
    single = {"branches": [{"events": [peak]}]}
    pair = {"branches": [{"events": [peak, right]}, {"events": [peak]}]}
    other = {"branches": [{"events": [right]}]}
    assert projection == {"path": "img.png", "panels": [{"curves": [pair, other]}, {"curves": [single]}]}
    assert target_record("img.png", [dict(hidden, peak_C_state="visible", peak_C_use=False)]) is None


def broken_peaks():
    return (load().only(["event-number", "line-breaks"]).set("event-number", count=2)
            .set("line-breaks", number=2, length=.35).set("base", event="melting"))


def test_breaks_send_hidden_peaks_and_a_missing_tangent_contact_to_review(tmp_path):
    out = generate(broken_peaks(), 2, 0, tmp_path / "set")
    assert run_info(out)["image_routes"] == {"numeric": 0, "refusal": 0, "review": 2, "empty": 0}
    assert (out / "review.txt").read_text(encoding="utf-8") == "0/0.png\n0/1.png\n"
    assert not read_jsonl(out / "targets.jsonl")
    rows = read_csv(out / "labels.csv")
    assert len(rows) == 4 and all(r["peak_C"] and r["peak_reason"] == "line_break" for r in rows)
    assert all(r["dH_reason"] == "incomplete_interval" and not available_targets(r) for r in rows)
    first, second = read_jsonl(out / "plots.jsonl")
    gaps = first["curves"][0]["info"]["line-breaks"]["gaps_C"][0]
    for row, (lo, hi) in zip(rows[:2], gaps, strict=True):
        assert lo < float(row["left_C"]) < float(row["peak_C"]) < float(row["right_C"]) < hi
    # Seed 1 exposes the first intercept but loses the steepest point on its rising flank.
    lo, hi = second["curves"][0]["info"]["line-breaks"]["gaps_C"][0][0]
    assert float(rows[2]["left_C"]) < lo < 162.74 < float(rows[2]["peak_C"]) < hi
    assert rows[2]["left_reason"] == rows[2]["left_C_reason"] == "missing_tangent_contact"
    assert rows[2]["left_state"] == rows[2]["left_C_state"] == "review"


def test_breaks_leave_one_boundary_and_no_placeholder_for_the_other_event(tmp_path):
    out = generate(broken_peaks(), 1, 27, tmp_path / "set")
    assert run_info(out)["image_routes"] == {"numeric": 1, "refusal": 0, "review": 0, "empty": 0}
    assert all((out / f"{route}.txt").read_bytes() == b"" for route in ROUTES)
    a, b = read_csv(out / "labels.csv")
    assert a["path"] == b["path"] == "0/27.png" and not available_targets(b)
    assert a["peak_reason"] == b["peak_reason"] == "line_break"
    # The first gap starts after the left tangent contact and before the summit.
    rec, = read_jsonl(out / "plots.jsonl")
    lo, hi = rec["curves"][0]["info"]["line-breaks"]["gaps_C"][0][0]
    assert float(a["left_C"]) < 191.34 < lo < float(a["peak_C"]) < hi
    assert a["left_reason"] == "stroke_present" and set(available_targets(a)) == {"left", "left_C"}
    event = {"left": [float(a["left_x"]), float(a["left_y"])], "left_C": float(a["left_C"])}
    curve = {"branches": [{"events": [event]}]}
    assert read_jsonl(out / "targets.jsonl") == [{"path": a["path"], "panels": [{"curves": [curve]}]}]


def test_rebuild_targets_from_csv_with_branches_and_missing_y_scale(tmp_path):
    cfg = (load().only(["panels", "return-loop", "curve-count", "y-numbers", "event-number"])
           .set("panels", rows=1, cols=2).set("curve-count", count=2).set("event-number", count=2)
           .set("base", event="melting"))
    out = generate(cfg, 1, 3, tmp_path / "set")
    run = run_info(out)
    assert run["mutators_on"] == ["curve-count", "panels", "event-number", "return-loop", "y-numbers"]
    rows = read_csv(out / "labels.csv")
    projected, = read_jsonl(out / "targets.jsonl")
    assert projected == json.loads(json.dumps(target_record(rows[0]["path"], rows)))
    assert len(projected["panels"]) == 2
    for panel in projected["panels"]:
        assert len(panel["curves"]) == 2
        for curve in panel["curves"]:
            assert len(curve["branches"]) == 2
            for branch in curve["branches"]:
                assert len(branch["events"]) == 2
                for event in branch["events"]:
                    assert {"peak", "peak_C"} <= set(event) <= {"left", "right", "peak", "left_C", "right_C", "peak_C"}
    assert all(r["dH"] and r["event_y"] for r in rows)


def test_a_plot_that_cannot_be_made_is_skipped(tmp_path, capsys):
    with with_test_mutators() as cfg:
        out = generate(cfg.only(["test-fail"]), 4, 5, tmp_path / "set")  # seed 7 fails
    failed = read_csv(out / "failed.csv")
    assert failed == [{"seed": "7", "reason": "this plot cannot be made"}]
    assert sorted(p.name for p in (out / "0").iterdir()) == ["5.png", "6.png", "8.png"]
    assert [int(r["seed"]) for r in read_csv(out / "labels.csv")] == [5, 6, 8]
    assert [json.loads(line)["seed"] for line in open(out / "plots.jsonl", encoding="utf-8")] == [5, 6, 8]
    assert [r["path"] for r in read_jsonl(out / "targets.jsonl")] == ["0/5.png", "0/6.png", "0/8.png"]
    assert run_info(out)["failed"] == 1
    assert "1 of 4 plots skipped" in capsys.readouterr().out
    assert not list(out.rglob("*.tmp"))


def test_other_errors_stop_the_run(tmp_path):
    with with_test_mutators() as cfg:
        with pytest.raises(ZeroDivisionError, match="a bug in a mutator"):
            generate(cfg.only(["test-bug"]), 4, 5, tmp_path / "bug")  # seed 6 raises
        assert not list((tmp_path / "bug").rglob("*.tmp"))
        assert not any((tmp_path / "bug" / name).exists() for name in FILES if name != "config.yaml")
        with pytest.raises(PlotFailed, match="all 3 plots failed; the first: seed 5: no plot can be made"):
            generate(cfg.only(["test-fail-all"]), 3, 5, tmp_path / "all")
        assert len(read_csv(tmp_path / "all" / "failed.csv")) == 3
        assert run_info(tmp_path / "all")["failed"] == 3
        assert not read_jsonl(tmp_path / "all" / "targets.jsonl")


def test_refuses_a_folder_with_files_and_large_seeds(tmp_path):
    (tmp_path / "old.txt").write_text("x")
    with pytest.raises(FileExistsError):
        generate(load(), 1, 1, tmp_path)
    with pytest.raises(ValueError, match="seeds are integers"):
        generate(load(), 2, 2**32 - 1, tmp_path / "new")


def test_workers_give_the_same_files(tmp_path):
    one = generate(load(), 6, 3000, tmp_path / "one", workers=1)
    two = generate(load(), 6, 3000, tmp_path / "two", workers=2)
    for name in FILES:
        if name != "run.json":
            assert (one / name).read_bytes() == (two / name).read_bytes(), name
    assert dict(run_info(one), workers=2) == run_info(two)
    for seed in range(3000, 3006):
        assert (one / "3" / f"{seed}.png").read_bytes() == (two / "3" / f"{seed}.png").read_bytes()


def test_parallel_queue_has_bounded_lookahead(monkeypatch):
    module = import_module("dscgen.generate")
    monkeypatch.setattr(module, "Pool", ThreadPool)
    monkeypatch.setattr(module, "_make_files", lambda seed: seed)
    submitted = []

    def jobs():
        for seed in range(20):
            submitted.append(seed)
            yield seed

    for i, result in zip(range(20), module._results(jobs(), workers=2), strict=True):
        assert result == i
        assert len(submitted) <= i + 4


def test_unit_columns_name_the_units_drawn(tmp_path):
    with with_test_mutators() as cfg:
        rows = read_csv(generate(cfg, 6, 40, tmp_path / "a") / "labels.csv")
        for r in rows:
            assert (r["x_unit"], r["y_unit"]) == (("K", "W/g") if r["units"] == "K_Wg" else ("°C", "mW"))
        rows = read_csv(generate(cfg.only(["test-units"]), 3, 40, tmp_path / "b") / "labels.csv")
        assert {r["y_unit"] for r in rows} == {"a.u."}


def test_rate_column_and_record_come_from_the_curves(tmp_path):
    with with_test_mutators() as cfg:
        out = generate(cfg, 3, 50, tmp_path / "base")
        assert {r["rate_K_per_min"] for r in read_csv(out / "labels.csv")} == {"10.0"}
        assert {json.loads(line)["rate_K_per_min"] for line in open(out / "plots.jsonl", encoding="utf-8")} == {10.0}
        cfg = cfg.only(["test-curves", "test-rates"]).set("test-curves", k=[2, 2])
        out = generate(cfg, 3, 50, tmp_path / "rates")
        rows = read_csv(out / "labels.csv")
        assert all(float(r["rate_K_per_min"]) == 5.0 * (int(r["curve"]) + 1) for r in rows)
        records = [json.loads(line) for line in open(out / "plots.jsonl", encoding="utf-8")]
        assert all(rec["rate_K_per_min"] == [5.0, 10.0] for rec in records)
        out = generate(cfg.only(["test-rate"]), 2, 50, tmp_path / "one")  # every curve at 20 K/min: one value
        assert {json.loads(line)["rate_K_per_min"] for line in open(out / "plots.jsonl", encoding="utf-8")} == {20.0}


def test_noise_sigma_is_the_noise_as_a_share_of_the_highest_event(tmp_path):
    levels = {"low": 0.005, "medium": 0.02, "high": 0.05}
    with with_test_mutators() as cfg:
        rows = read_csv(generate(cfg, 12, 60, tmp_path / "base") / "labels.csv")
        assert all(r["noise_sigma"] == str(levels[r["noise"]]) for r in rows)  # exactly the level, as written
        rows = read_csv(generate(cfg.only(["test-noise-sd"]), 3, 60, tmp_path / "set") / "labels.csv")
        assert all(r["noise_sigma"] == "0.1" for r in rows)


def test_noise_sigma_keeps_the_share_it_was_set_from():
    from types import SimpleNamespace
    from dscgen.labels import noise_sigma
    h = 3.0725153012591817
    assert (0.05 * h) / h == 0.05000000000000001  # the last bit lost by dividing back
    assert noise_sigma(SimpleNamespace(noise_sd=0.05 * h, parent=None, highest=SimpleNamespace(height=h))) == 0.05


def test_t_start_is_the_window_start_and_noise_sigma_ignores_plot_units(tmp_path):
    with with_test_mutators() as cfg:
        cfg = cfg.set("base", event=["melting", "crystallization"])
        base = read_csv(generate(cfg, 4, 80, tmp_path / "base") / "labels.csv")
        records = [json.loads(line) for line in open(tmp_path / "base" / "plots.jsonl", encoding="utf-8")]
        starts = {rec["seed"]: rec["window"]["start_C"] for rec in records}
        assert all(float(r["T_start_C"]) == starts[int(r["seed"])] for r in base)
        for mutators in (["test-late-start"], ["test-branch"]):  # a curve starting later; a branch on cooling
            rows = read_csv(generate(cfg.only(mutators), 4, 80, tmp_path / mutators[0]) / "labels.csv")
            assert all(float(r["T_start_C"]) == starts[int(r["seed"])] for r in rows), mutators
        scaled = read_csv(generate(cfg.only(["test-y-map"]), 4, 80, tmp_path / "y-map") / "labels.csv")
        assert [r["noise_sigma"] for r in scaled] == [r["noise_sigma"] for r in base]  # plot units do not count
