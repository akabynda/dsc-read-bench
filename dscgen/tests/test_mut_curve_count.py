"""Item 87, curve-count."""
import csv

import pytest
from matplotlib.colors import to_hex

from dscgen import ConfigError, generate, load, make_plot
from dscgen.stages import PALETTE

from .helpers import with_test_mutators


def cfg_with(count):
    return load().only(["curve-count"]).set("curve-count", count=count)


def test_count_one_is_the_base_plot():
    for seed in range(6):
        assert make_plot(cfg_with([1, 1]), seed).output == make_plot(load(), seed).output


def test_curves_are_drawn_and_labelled(tmp_path):
    out = generate(cfg_with([2, 4]), 10, 300, tmp_path / "set")
    rows = list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))
    for seed in range(300, 310):
        s = make_plot(cfg_with([2, 4]), seed)
        k = s.runs["curve-count"].values["count"][0]
        assert 2 <= k <= 4 and len(s.curves) == k and len(s.spec.lines) == k
        mine = [r for r in rows if int(r["seed"]) == seed]
        assert sorted(int(r["curve"]) for r in mine) == list(range(k))  # one event per curve by default
        assert all(int(r["n_curves"]) == k and r["layout"] in ("overlaid", "shifted", "stacked") for r in mine)


def test_more_curves_than_the_palette():
    seen_distinct = seen_names = 0
    for seed in range(40):
        s = make_plot(cfg_with([9, 9]), seed)
        colors = [c.color for c in s.curves]
        assert len(colors) == 9
        if s.layout["colors"] != "close":  # close: shades around one palette color
            assert set(colors) <= {to_hex(p) for p in PALETTE}
        if s.layout["colors"] == "distinct":
            seen_distinct += 1
            assert len(set(colors[:len(PALETTE)])) == len(PALETTE)  # each palette color once, then random from it
        if s.layout["legend"]:
            seen_names += 1
            names = [c.label for c in s.curves]
            assert names in (["Curve " + str(i) for i in range(1, 10)], [str(i) for i in range(1, 10)],
                             ["Sample " + x for x in "ABCDEFGHI"])
        if seen_distinct and seen_names > 2:
            break
    assert seen_distinct and seen_names > 2


def test_limits():
    with pytest.raises(ConfigError, match="below the limit"):
        cfg_with([0, 3])
    with pytest.raises(ConfigError, match="A = 5 > B = 2"):
        cfg_with([5, 2])


def test_other_draws_stay():
    with with_test_mutators() as cfg:
        for seed in range(5):
            a = make_plot(cfg.only(["test-int"]), seed)
            b = make_plot(cfg.only(["test-int", "curve-count"]), seed)
            assert a.runs["test-int"].values == b.runs["test-int"].values
            assert a.knobs == b.knobs and a.mass_mg == b.mass_mg and a.window.mid == b.window.mid
            assert a.curves[0].events[0].kind == b.curves[0].events[0].kind
