"""generate(): files, records, skipped plots, atomic writes, the same result with any number of workers."""
import csv
import json

import pytest

from dscgen import MUTATORS, PlotFailed, generate, load
from dscgen.config import read_yaml
from dscgen.labels import columns

from .helpers import with_test_mutators


def read_csv(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


def test_outputs(tmp_path):
    out = generate(load(), 5, 2000, tmp_path / "set")
    assert sorted(p.name for p in out.iterdir()) == ["2", "config.yaml", "failed.csv", "labels.csv", "plots.jsonl",
                                                     "run.json"]
    assert sorted(p.name for p in (out / "2").iterdir()) == [f"{s}.png" for s in range(2000, 2005)]
    rows = read_csv(out / "labels.csv")
    assert list(rows[0]) == columns(MUTATORS) and len(rows) == 5
    assert read_csv(out / "failed.csv") == []
    records = [json.loads(line) for line in open(out / "plots.jsonl", encoding="utf-8")]
    assert [r["seed"] for r in records] == list(range(2000, 2005))
    for rec, row in zip(records, rows):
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
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run["n"] == 5 and run["first_seed"] == 2000 and run["versions"]["numpy"]
    assert not list(out.rglob("*.tmp"))


def test_a_plot_that_cannot_be_made_is_skipped(tmp_path, capsys):
    with with_test_mutators() as cfg:
        out = generate(cfg.only(["test-fail"]), 4, 5, tmp_path / "set")  # seed 7 fails
    failed = read_csv(out / "failed.csv")
    assert failed == [{"seed": "7", "reason": "this plot cannot be made"}]
    assert sorted(p.name for p in (out / "0").iterdir()) == ["5.png", "6.png", "8.png"]
    assert [int(r["seed"]) for r in read_csv(out / "labels.csv")] == [5, 6, 8]
    assert [json.loads(line)["seed"] for line in open(out / "plots.jsonl", encoding="utf-8")] == [5, 6, 8]
    assert "1 of 4 plots skipped" in capsys.readouterr().out
    assert not list(out.rglob("*.tmp"))


def test_other_errors_stop_the_run(tmp_path):
    with with_test_mutators() as cfg:
        with pytest.raises(ZeroDivisionError, match="a bug in a mutator"):
            generate(cfg.only(["test-bug"]), 4, 5, tmp_path / "bug")  # seed 6 raises
        assert not list((tmp_path / "bug").rglob("*.tmp")) and not (tmp_path / "bug" / "labels.csv").exists()
        with pytest.raises(PlotFailed, match="all 3 plots failed; the first: seed 5: no plot can be made"):
            generate(cfg.only(["test-fail-all"]), 3, 5, tmp_path / "all")
        assert len(read_csv(tmp_path / "all" / "failed.csv")) == 3


def test_refuses_a_folder_with_files_and_large_seeds(tmp_path):
    (tmp_path / "old.txt").write_text("x")
    with pytest.raises(FileExistsError):
        generate(load(), 1, 1, tmp_path)
    with pytest.raises(ValueError, match="seeds are integers"):
        generate(load(), 2, 2**32 - 1, tmp_path / "new")


def test_workers_give_the_same_files(tmp_path):
    one = generate(load(), 6, 3000, tmp_path / "one", workers=1)
    two = generate(load(), 6, 3000, tmp_path / "two", workers=2)
    for name in ("labels.csv", "plots.jsonl", "config.yaml", "failed.csv"):
        assert (one / name).read_bytes() == (two / name).read_bytes(), name
    for seed in range(3000, 3006):
        assert (one / "3" / f"{seed}.png").read_bytes() == (two / "3" / f"{seed}.png").read_bytes()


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
