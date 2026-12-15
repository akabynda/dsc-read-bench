"""Dataset layout warnings belong to the image, including images without event rows."""
import pytest

from dscgen import MUTATORS, generate, inspect_geometry, load, make_plot
from dscgen import __main__ as cli
from dscgen.labels import columns, record, rows

from .test_generate import FILES, checked_plot, read_csv, read_jsonl, run_info


def _three_curves():
    return load().only("curve-count").set("curve-count", count=3)


def test_second_panel_flags_every_row_and_workers_preserve_files(tmp_path, capsys):
    cfg = _three_curves().set("panels", on=True, rows=1, cols=2)
    one = generate(cfg, 2, 3, tmp_path / "one")
    assert "1 of 2 saved plots with layout warnings" in capsys.readouterr().out
    run = run_info(one)
    assert run["strict"] is False and run["warned"] == 1 and run["written"] == 2
    flagged, clean = read_jsonl(one / "plots.jsonl")
    assert [flagged["seed"], clean["seed"]] == [3, 4]
    assert {w["panel"] for w in flagged["layout_warnings"]} == {1}
    assert clean["layout_warnings"] == [] and read_csv(one / "failed.csv") == []
    labels = read_csv(one / "labels.csv")
    assert [(r["seed"], r["panel"], r["layout_warning"]) for r in labels] == [
        (seed, panel, flag) for seed, flag in [("3", "1"), ("4", "0")] for panel in "01" for _ in range(3)]

    two = generate(cfg, 2, 3, tmp_path / "two", workers=2)
    assert dict(run, workers=2) == run_info(two)
    for path in [*FILES, flagged["path"], clean["path"]]:
        if path != "run.json":
            assert (one / path).read_bytes() == (two / path).read_bytes()


def test_strict_cli_skips_only_flagged_seeds_and_matches_check(tmp_path, capsys):
    path = tmp_path / "cfg.yaml"
    cfg = _three_curves()
    cfg.save(path)
    args = ["check", str(path), "--sample", "3", "--first-seed", "1"]
    cli.main(args)
    prediction = capsys.readouterr().out
    assert "0 skipped by PlotFailed (0%), 1 with layout warnings" in prediction
    cli.main([*args, "--strict"])
    strict = capsys.readouterr().out
    assert "1 skipped by PlotFailed (33%), 0 with layout warnings" in strict
    out = tmp_path / "set"
    cli.main(["generate", str(path), "3", "1", str(out), "--strict", "--workers", "2"])
    run = run_info(out)
    assert run["strict"] is True and run["warned"] == 0 and run["failed"] == 1
    failed, = read_csv(out / "failed.csv")
    assert failed["seed"] == "2" and failed["reason"] in strict and failed["reason"] in prediction
    assert sorted(p.name for p in (out / "0").iterdir()) == ["1.png", "3.png"]
    assert [(r["seed"], r["layout_warnings"]) for r in read_jsonl(out / "plots.jsonl")] == [(1, []), (3, [])]
    assert [r["layout_warning"] for r in read_csv(out / "labels.csv")] == ["0"] * 6
    assert not list(out.rglob("*.tmp"))


def test_warned_image_without_drawn_events_still_counts(tmp_path):
    cfg = _three_curves().set("event-number", on=True, count=[0, 1])
    out = generate(cfg, 1, 2, tmp_path / "set")
    rec, labels = checked_plot(out)
    assert not labels and all(c["n_events"] == 0 for c in rec["curves"])
    assert rec["layout_warnings"] and run_info(out)["warned"] == 1
    assert rec["layout_warnings"] == inspect_geometry(cfg, 2, strict=False)["layout_warnings"]


def test_multiple_warnings_keep_the_original_seed_and_requested_curves(tmp_path):
    cfg = (load().only(["event-temperature", "plot-title-visible", "panel-letter", "curve-count",
                        "name-place", "rate-text"]).set("curve-count", count=4)
           .set("name-place", place="start").set("rate-text", place="at each curve"))
    out = generate(cfg, 1, 3439118837, tmp_path / "set")
    rec, labels = checked_plot(out)
    assert rec["seed"] == 3439118837 and rec["n_curves"] == len(labels) == 4
    assert rec["mutators"]["name-place"]["place"] == ["start"]
    assert rec["mutators"]["rate-text"]["place"] == ["at each curve"]
    warnings = rec["layout_warnings"]
    assert {w["code"] for w in warnings} >= {"text-collision", "text-curve"}
    assert all(w["panel"] == 0 and w["reason"] for w in warnings)
    assert run_info(out)["warned"] == 1 and all(r["layout_warning"] == "1" for r in labels)


def test_unchecked_single_scene_is_distinct_from_a_clean_dataset_plot(tmp_path):
    cfg = load()
    scene = make_plot(cfg, 1)
    row, = rows(scene, "1.png", columns(MUTATORS))
    assert row["layout_warning"] is None and record(scene, "1.png")["layout_warnings"] is None
    with pytest.raises(ValueError, match="strict"):
        generate(cfg, 1, 1, tmp_path / "set", strict=None)
    assert not (tmp_path / "set").exists()
    with pytest.raises(ValueError, match="strict"):
        cfg.check(sample=1, strict=None)
