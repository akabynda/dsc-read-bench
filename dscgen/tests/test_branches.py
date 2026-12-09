"""Linked branches: a second line of a curve with its own events, rows, direction and noise, in the curve's color."""
import csv
import io
import json

import numpy as np
from PIL import Image

from dscgen import generate, make_plot

from .helpers import ink, with_test_mutators


def test_a_branch_has_its_own_rows_direction_and_noise(tmp_path):
    with with_test_mutators() as cfg:
        cfg = cfg.only(["test-branch", "test-curves"]).set("test-curves", k=[1, 2]).set("base", noise="low")
        out = generate(cfg, 6, 70, tmp_path / "set")
        s = make_plot(cfg, 72)
    rows = list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))
    records = [json.loads(line) for line in open(out / "plots.jsonl", encoding="utf-8")]
    for rec in records:
        mine = [r for r in rows if int(r["seed"]) == rec["seed"]]
        for c in rec["curves"]:
            (b,) = c["branches"]
            main = [r for r in mine if int(r["curve"]) == c["index"] and r["branch"] == "0"]
            back = [r for r in mine if int(r["curve"]) == c["index"] and r["branch"] == "1"]
            assert len(main) == len(back) == c["n_events"] == b["n_events"]
            assert all(r["direction"] == "heating" for r in main) and all(r["direction"] == "cooling" for r in back)
            assert {r["color"] for r in back} == {c["color"]} and b["color"] == c["color"]
            for r0, r1 in zip(main, back):
                if r0["peak_C"]:  # the same event, its onset on the other edge on cooling
                    assert float(r1["onset_C"]) > float(r1["peak_C"]) > float(r0["onset_C"])
    for c in s.curves:
        (b,) = c.branches
        assert b.parent is c and b.branch == 1 and b.noise_sd == c.noise_sd and b.T is c.T
        assert not np.array_equal(b.noise_values, c.noise_values)  # its own noise stream
    a = ink(Image.open(io.BytesIO(s.output)))
    branch_points = [(n, xy) for n, xy in zip(s.points["names"], s.image.xy) if len(n) == 4 and n[0] == "peak"]
    for name, (x, y) in branch_points:
        assert a[int(y) - 2:int(y) + 3, int(x) - 2:int(x) + 3].max() > 0.5, name


def test_branches_leave_the_plot_alone_when_absent():
    with with_test_mutators() as cfg:
        s = make_plot(cfg, 3)
    assert all(c.branches == [] and c.lines == [c] for c in s.curves)
    assert [line.branch for line in s.spec.lines] == [0]
