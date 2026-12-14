"""One figure per seed, even on failure. Only details contain the per-DPI contacts."""
import json

import pytest

from dscgen import __main__ as cli
from dscgen.pipeline import MAX_SEED


def test_default_summary(capsys):
    cli.main(["geometry"])
    result = json.loads(capsys.readouterr().out)
    assert result["requested"] == [] and result["n"] == 1
    assert result["first_seed"] == result["last_seed"] == 0
    assert result["counts"]["ok"] == 1


def test_config_and_warning_in_details(capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "chosen.yaml"
    config.write_text("mutators:\n  curve-spacing: {on: true}\n  dpi: {on: true, p: 0}\n  jpeg: {on: true}\n")
    cli.main(["geometry", config.name, "--sample", "2", "--first-seed", "3", "--details"])
    reports = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["seed"] for r in reports] == [3, 4]
    for r in reports:
        assert set(r["requested"]) == {"curve-spacing", "dpi", "jpeg"}
        assert r["status"] == "warning" and r["notices"][0]["key"] == "curve-spacing"
        assert r["panels"][0]["skipped"] == ["dpi"] and r["deferred"] == ["jpeg"]
        assert r["checks"][0]["objects"]
    assert list(tmp_path.iterdir()) == [config]


@pytest.mark.parametrize("details", [False, True])
def test_count_scenes_and_finish_before_exit(monkeypatch, capsys, details):
    hit = dict(rule="legend-curve", severity="warning")
    notice = dict(key="strips", reason="requires at least two curves")

    def inspect(cfg, seed):
        panel = dict(applied=["strips"], skipped=[], pending=[])
        report = dict(seed=seed, requested=["strips", "jpeg"], status="ok", reason=None, plot_failure=None,
                      panels=[panel], deferred=["jpeg"],
                      adjustments=[], panel_failures=[], notices=[], checks=[])
        if seed == 5:
            report.update(status="error", reason="collision", checks=[dict(contacts=[
                dict(rule="text-text", severity="error"), dict(hit, severity="info")])])
        elif seed == 6:
            report.update(status="error", reason="no room", plot_failure="no room",
                          panels=[dict(applied=[], skipped=[], pending=["strips"])])
        elif seed in (7, 8):
            report.update(status="warning", reason="one curve", checks=[dict(contacts=[hit, hit])] * 2,
                          panels=[panel, panel, dict(applied=[], skipped=["strips"], pending=[])],
                          notices=[dict(notice, panel=p) for p in (0, 1)])
        else:
            report.update(adjustments=[{}, {}], panel_failures=[{}, {}])
        return report

    monkeypatch.setattr(cli, "inspect_geometry", inspect)
    args = ["geometry", "--first-seed", "5", "--sample", "5"]
    with pytest.raises(SystemExit) as exc:
        cli.main(args + (["--details"] if details else []))
    assert exc.value.code == 1
    out = capsys.readouterr().out
    if details:
        assert [json.loads(line)["seed"] for line in out.splitlines()] == list(range(5, 10))
        return
    result = json.loads(out)
    assert (result["n"], result["first_seed"], result["last_seed"]) == (5, 5, 9)
    assert result["counts"] == dict(ok=1, warning=2, error=2, plot_failure=1, adjusted=1, retried=1, notices=2)
    assert result["mutators"]["strips"] == dict(called=4, skipped=2, pending=1, deferred=0)
    assert result["mutators"]["jpeg"] == dict(called=0, skipped=0, pending=0, deferred=5)
    assert result["examples"]["plot_failure"] == dict(seed=6, reason="no room")
    assert result["notices"] == [dict(notice, scenes=2, example_seed=7)]
    assert result["rules"] == [dict(hit, severity="info", scenes=1, example_seed=5),
                               dict(hit, scenes=2, example_seed=7),
                               dict(rule="text-text", severity="error", scenes=1, example_seed=5)]


@pytest.mark.parametrize("first,n", [(0, 0), (3, -1), (-1, 1), (MAX_SEED - 1, 2)])
def test_invalid_range_before_first_report(first, n, capsys, monkeypatch):
    monkeypatch.setattr(cli, "inspect_geometry", lambda *_: pytest.fail("invalid seed range"))
    with pytest.raises(SystemExit) as exc:
        cli.main(["geometry", "--first-seed", str(first), "--sample", str(n), "--details"])
    assert exc.value.code == 2 and not capsys.readouterr().out
