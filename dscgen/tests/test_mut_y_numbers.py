"""Item 67, y-numbers."""
import pytest

from dscgen import MUTATORS, ConfigError, load, make_plot
from dscgen.mutator import Mutator

from .test_mut_unit_at_end import PROBE, probed, with_probe
from .test_points import check_scene

KEY = "y-numbers"


def test_no_vertical_number_is_shown_and_the_rest_is_the_base():
    with with_probe() as cfg:
        for seed in range(30):
            s, base = probed(cfg, [KEY], seed), probed(cfg, [], seed)
            y, by = s.info["probe"]["main"]["y"], base.info["probe"]["main"]["y"]
            assert by["texts"] and any(a for a, _ in by["numbers_shown"])
            assert not any(a or b for a, b in y["numbers_shown"]) and not y["offset_shown"]
            assert s.info["probe"]["main"]["offset"] == "" and s.geometry["y_offset_text"] == ""
            assert y["marks"] == by["marks"] and y["locs"] == by["locs"] and all(a for a, _ in y["marks"])  # ticks stay
            assert s.info["probe"]["main"]["x"]["texts"] == base.info["probe"]["main"]["x"]["texts"]
            assert s.info["probe"]["main"]["ylabel"] == base.info["probe"]["main"]["ylabel"]
            assert s.geometry["ylim"] == base.geometry["ylim"] and s.geometry["y_step"] > 0
            assert s.geometry["pos"][0] < base.geometry["pos"][0]  # the box grows to the left: no room for numbers


def _big(scene, m):
    """Numbers in the millions, which matplotlib writes with an offset text."""
    for c in scene.curves:
        c.y_map = (lambda old: lambda v: old(v) * 1e7)(c.y_map)


def test_the_offset_text_goes_too():
    big = Mutator(9102, "test-big", "layout", {}, _big)
    with with_probe() as cfg:
        MUTATORS[big.key] = big
        try:
            cfg = cfg.update({"mutators": {big.key: {"on": False, "p": 1}}})
            before = probed(cfg, [big.key], 1)
            after = probed(cfg, [big.key, KEY], 1)
        finally:
            MUTATORS.pop(big.key, None)
    assert before.geometry["y_offset_text"] != "" and before.info["probe"]["main"]["y"]["offset_shown"]
    assert after.geometry["y_offset_text"] == "" and not after.info["probe"]["main"]["y"]["offset_shown"]


def test_every_axes_is_covered():
    with with_probe() as cfg:
        cfg = cfg.only(["test-curves", "test-right-axis", "test-inset", KEY, PROBE.key]).set("test-curves", k=[2, 2])
        s = make_plot(cfg, 2)
    assert set(s.info["probe"]) == {"main", "right", "inset"}
    for name, axes in s.info["probe"].items():
        assert not any(a or b for a, b in axes["y"]["numbers_shown"]), name
        assert axes["x"]["texts"] and any(a for a, _ in axes["x"]["numbers_shown"]), name


def test_the_rows_keep_the_axis_limits():
    cfg = load().only([KEY]).set("base", noise="low")
    for seed in range(4):
        s, base = make_plot(cfg, seed), make_plot(load().set("base", noise="low"), seed)
        assert s.geometry["ylim"] == base.geometry["ylim"]


def test_points_stay_on_the_drawn_ink():
    cfg = load().only([KEY]).set("base", noise="low")
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(12)) == 12


def test_off_is_the_base():
    cfg = load().only([KEY]).set(KEY, p=0)
    for seed in range(4):
        assert make_plot(cfg, seed).output == make_plot(load(), seed).output


def test_the_config_takes_no_parameters():
    with pytest.raises(ConfigError, match="unknown settings"):
        load().set(KEY, side="left")


def _near_thousand(scene, m):
    """The last curve's numbers around 1001.25 with a small spread, so its axis gets an offset text like "+1.0011e3"."""
    c = scene.curves[-1]
    c.y_map = (lambda old: lambda v: old(v) * 0.01 + 1001.25)(c.y_map)


def test_the_offset_of_a_right_axis_is_gone_with_the_comma_on_too():
    shift = Mutator(9104, "test-near-thousand", "layout", {}, _near_thousand)
    seen = 0
    with with_probe() as cfg:
        MUTATORS[shift.key] = shift
        try:
            cfg = cfg.update({"mutators": {shift.key: {"on": False, "p": 1}}})
            cfg = cfg.only(["test-curves", "test-right-axis", shift.key, PROBE.key]).set("test-curves", k=[2, 2])
            for seed in range(8):
                before = make_plot(cfg, seed)
                if not before.info["probe"]["right"]["offset"]:
                    continue
                seen += 1
                for others in ([KEY], [KEY, "decimal-sign"]):
                    s = make_plot(cfg.only(list(cfg.on_keys()) + others), seed)
                    assert s.info["probe"]["right"]["offset"] == "" and s.geometry["axes"]["right"]["y_offset_text"] == ""
                    assert not s.info["probe"]["right"]["y"]["offset_shown"]
        finally:
            MUTATORS.pop(shift.key, None)
    assert seen >= 2


def test_the_row_column_says_the_numbers_are_hidden(tmp_path):
    import csv

    from dscgen import generate
    for p, want in ((1, "0"), (0, "")):
        out = generate(load().only([KEY]).set(KEY, p=p), 3, 5, tmp_path / f"set{p}")
        rows = list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))
        assert rows and {r["y_numbers_shown"] for r in rows} == {want}
    out = generate(load(), 2, 5, tmp_path / "base")
    assert {r["y_numbers_shown"] for r in csv.DictReader(open(out / "labels.csv", encoding="utf-8"))} == {""}
