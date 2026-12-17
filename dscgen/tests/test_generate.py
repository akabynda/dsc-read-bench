"""generate(): files, records, skipped plots, atomic writes, the same result with any number of workers."""
import csv
import json
from importlib import import_module
from multiprocessing.pool import ThreadPool

import numpy as np
import pytest
from PIL import Image

from dscgen import MUTATORS, PlotFailed, generate, load, make_plot
from dscgen.chain import ordered_keys
from dscgen.config import read_yaml
from dscgen.labels import columns

from .helpers import with_test_mutators

FILES = ["config.yaml", "failed.csv", "labels.csv", "plots.jsonl", "run.json"]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def run_info(out):
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert "image_routes" not in run and run["written"] + run["failed"] == run["n"]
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
    assert "image_route" not in rows[0]
    assert not any(key.endswith(("_state", "_reason", "_use")) for key in rows[0])
    for rec, row in zip(records, rows, strict=True):
        assert row["path"] == rec["path"]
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
    assert run["written"] == 5
    assert not list(out.rglob("*.tmp"))


def checked_plot(out):
    """Match the CSV to every drawn event, including its values, coordinates and recording order."""
    rec, = read_jsonl(out / "plots.jsonl")
    assert run_info(out)["written"] == 1 and (out / rec["path"]).is_file()
    assert "image_route" not in rec
    rows = read_csv(out / "labels.csv")
    items = [(line, ev) for panel in [rec, *rec.get("panels", [])] for c in panel["curves"]
             for line in [c, *c["branches"]] for ev in line["events"] if ev["drawn"]]
    for r, (line, ev) in zip(rows, items, strict=True):
        assert "masks" not in ev and r["path"] == rec["path"]
        assert [int(r[k]) for k in ("panel", "curve", "branch", "event_number", "event_index")] == [
            line["panel"], line["index"], line["branch"], ev["event_number"], ev["index"]]
        assert r["direction"] == line["direction"] and r["event_direction"] == ev["direction"]
        assert r["event"] == ev["type"]
        for key in ("onset_C", "peak_C", "tg_C", "dH"):
            assert (float(r[key]) if r[key] else None) == ev["truth"][key]
        center = "tg" if ev["type"] == "glass_transition" else "peak"
        assert float(r["event_y"]) == ev["plot_points"][center][1]
        assert bool(r["dH"]) == (center == "peak")
        ref = ev["reference"]
        for kind in (center, "start", "end", "left", "right"):
            point = ref["points"][ref["sides"].get(kind, kind)]
            assert float(r[kind + "_C"]) == point["temperature_C"]
            assert [float(r[kind + "_x"]), float(r[kind + "_y"])] == point["xy_px"]
    return rec, rows


@pytest.mark.parametrize("event,center", [("crystallization", "peak"), ("glass_transition", "tg")])
def test_break_at_center_preserves_all_values(tmp_path, event, center):
    cfg = (load().only(["line-breaks"]).set("base", event=event, baseline="flat", noise="low")
           .set("line-breaks", number=1, length=.03))
    rec, (row,) = checked_plot(generate(cfg, 1, 24715, tmp_path / "gap"))
    _, (original,) = checked_plot(generate(cfg.only([]), 1, 24715, tmp_path / "intact"))
    (lo, hi), = rec["curves"][0]["info"]["line-breaks"]["gaps_C"][0]
    assert lo < float(row[center + "_C"]) < hi
    assert row[center + "_in_break"] == "1"
    assert row[center + "_hidden"] == "True" and original[center + "_hidden"] == "False"
    for key in row:
        if not key.endswith("_in_break") and key != center + "_hidden":
            assert row[key] == original[key], key


def test_crossing_curves_and_points_inside_translucent_legend(tmp_path):
    cfg = load().only(["curve-count"]).set("curve-count", count=4)
    scene = make_plot(cfg, 19)
    legend = scene.curves[0].handle.axes.get_legend()
    assert 0 < legend.get_frame().get_facecolor()[3] < 1
    a, b = scene.curves[1], scene.curves[3]
    assert np.array_equal(a.x, b.x) and (a.y - b.y).min() < 0 < (a.y - b.y).max()
    _, rows = checked_plot(generate(cfg, 1, 19, tmp_path / "set"))
    assert len(rows) == 4 and rows[2]["tg_covered"] == rows[3]["peak_covered"] == "1"
    assert rows[2]["tg_hidden"] == rows[3]["peak_hidden"] == "False"


def test_blank_image_keeps_its_event(tmp_path):
    cfg = load().only(["curve-thickness", "dpi", "two-color"])
    out = generate(cfg, 1, 6686, tmp_path / "set")
    rec, (row,) = checked_plot(out)
    with Image.open(out / rec["path"]) as im:
        assert im.convert("RGB").getextrema() == ((255, 255),) * 3
    assert float(row["peak_C"]) == 248.34 and float(row["dH"]) > 0
    assert rec["image"]["uniform"] and row["peak_hidden"] == row["start_hidden"] == row["end_hidden"] == "True"
    assert row["tg_C"] == row["tg_x"] == row["tg_y"] == ""


def test_empty_curves_and_return_branches_have_no_event_rows(tmp_path):
    cfg = load().only(["event-number", "return-loop"]).set("event-number", count=[0, 1])
    rec, rows = checked_plot(generate(cfg, 1, 1, tmp_path / "empty"))
    curve, = rec["curves"]
    back, = curve["branches"]
    assert curve["n_events"] == back["n_events"] == 0 and not rows
    assert not curve["events"][0]["drawn"] and back["events"] == []

    cfg = cfg.only(["event-number", "curve-count"]).set("curve-count", count=4)
    rec, rows = checked_plot(generate(cfg, 1, 1, tmp_path / "mixed"))
    assert [c["n_events"] for c in rec["curves"]] == [0, 1, 1, 0]
    assert [r["curve"] for r in rows] == ["1", "2"]


def test_multiple_peaks_in_breaks_keep_their_intercepts(tmp_path):
    cfg = (load().only(["event-number", "line-breaks"]).set("event-number", count=2)
           .set("line-breaks", number=2, length=.35).set("base", event="melting"))
    first, rows = checked_plot(generate(cfg, 1, 0, tmp_path / "both"))
    gaps = first["curves"][0]["info"]["line-breaks"]["gaps_C"][0]
    for row, (lo, hi) in zip(rows, gaps, strict=True):
        assert lo < float(row["left_C"]) < float(row["peak_C"]) < float(row["right_C"]) < hi
        assert row["left_in_break"] == row["right_in_break"] == row["peak_in_break"] == "1"
    for seed, contact in [(1, 162.74), (27, 191.34)]:
        rec, (a, b) = checked_plot(generate(cfg, 1, seed, tmp_path / str(seed)))
        lo, hi = rec["curves"][0]["info"]["line-breaks"]["gaps_C"][0][0]
        assert float(a["left_C"]) < min(contact, lo) < max(contact, lo) < float(a["peak_C"]) < hi
        assert (lo < contact) == (seed == 1)
        assert a["peak_in_break"] == b["peak_in_break"] == "1"


def test_all_panels_and_branches_without_y_numbers(tmp_path):
    cfg = (load().only(["panels", "return-loop", "curve-count", "y-numbers", "event-number"])
           .set("panels", rows=1, cols=2).set("curve-count", count=2).set("event-number", count=2)
           .set("base", event="melting"))
    out = generate(cfg, 1, 3, tmp_path / "set")
    assert run_info(out)["mutators_on"] == ["curve-count", "panels", "event-number", "return-loop", "y-numbers"]
    rec, rows = checked_plot(out)
    assert rec["grid"] == [1, 2]
    assert [(int(r["panel"]), int(r["curve"]), int(r["branch"]), int(r["event_number"])) for r in rows] == [
        (p, c, b, j) for p in range(2) for c in range(2) for b in range(2) for j in range(2)]
    assert {r["direction"] for r in rows} == {"heating", "cooling"}
    assert all(r["y_numbers_shown"] == "0" and r["dH"] and r["event_y"] for r in rows)


def test_a_plot_that_cannot_be_made_is_skipped(tmp_path, capsys):
    with with_test_mutators() as cfg:
        out = generate(cfg.only(["test-fail"]), 4, 5, tmp_path / "set")  # seed 7 fails
    failed = read_csv(out / "failed.csv")
    assert failed == [{"seed": "7", "reason": "this plot cannot be made"}]
    assert sorted(p.name for p in (out / "0").iterdir()) == ["5.png", "6.png", "8.png"]
    assert [int(r["seed"]) for r in read_csv(out / "labels.csv")] == [5, 6, 8]
    assert [json.loads(line)["seed"] for line in open(out / "plots.jsonl", encoding="utf-8")] == [5, 6, 8]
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
        assert not read_jsonl(tmp_path / "all" / "plots.jsonl") and not read_csv(tmp_path / "all" / "labels.csv")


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
