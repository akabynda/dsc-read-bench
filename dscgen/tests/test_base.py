"""With every mutator off, dscgen makes the benchmark's own plot: PNG bytes as render.draw writes them on this machine,
and the label row of cnn_reader/gen_data.make_one."""
import csv

import numpy as np

from dscgen import generate, load, make_plot
from dscgen.config import KNOBS

from .helpers import KNOB_NAMES, reference

SEEDS = range(1001, 1073)  # 72 seeds; the test checks that they cover every knob level


def test_png_and_labels_match_the_benchmark(tmp_path):
    out = generate(load(), len(SEEDS), SEEDS[0], tmp_path / "set")
    rows = {int(r["seed"]): r for r in csv.DictReader(open(out / "labels.csv", encoding="utf-8"))}
    assert sorted(rows) == list(SEEDS)  # one event per plot
    seen = {k: set() for k in KNOB_NAMES}
    for seed in SEEDS:
        want, _ = reference(seed, tmp_path / f"ref_{seed}.png")
        got = rows[seed]
        assert (out / got["path"]).read_bytes() == (tmp_path / f"ref_{seed}.png").read_bytes(), seed
        for k, v in want.items():
            if v is None:
                assert got[k] == "", (seed, k)
            elif isinstance(v, str):
                assert got[k] == v, (seed, k)
            else:
                assert float(got[k]) == float(v), (seed, k, got[k], v)
        for k in KNOB_NAMES:
            seen[k].add(want[k])
        assert got["n_curves"] == "1" and got["n_events"] == "1" and got["legend"] == "False"
    assert seen == {k: set(v) for k, v in KNOBS.items()}, "the seeds do not cover every knob level"


def test_curve_floats_match_make_curve(tmp_path):
    for seed in (1, 2, 3, 4, 5):
        _, curve = reference(seed, tmp_path / "ref.png")
        c = make_plot(load(), seed).curves[0]
        assert np.array_equal(c.T, curve["T"]) and np.array_equal(c.clean, curve["clean"])
        assert np.array_equal(c.noisy, curve["noisy"])


def test_narrowed_knob_keeps_the_other_knobs():
    full, narrow = load(), load().set("base", style="report")
    for seed in range(20):
        a, b = make_plot(full, seed), make_plot(narrow, seed)
        assert b.knobs["style"] == "report"
        assert {k: v for k, v in a.knobs.items() if k != "style"} == {k: v for k, v in b.knobs.items() if k != "style"}
        assert np.array_equal(a.curves[0].noisy, b.curves[0].noisy)
