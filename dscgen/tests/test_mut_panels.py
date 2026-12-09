"""Item 107, panels."""
import csv
import io
import json
from collections import Counter

import numpy as np
import pytest
from PIL import Image

from dscgen import ConfigError, generate, load, make_plot

from .helpers import ink

KEY = "panels"


def cfg_with(rows, cols):
    return load().only([KEY]).set(KEY, rows=rows, cols=cols)


def tops_on_ink(s):
    """Peak and Tg pixels of every panel on the drawn ink (each panel's span of the figure's points); their count."""
    a = ink(Image.open(io.BytesIO(s.output)))
    n = 0
    for p in s.panels:
        start, end = p.points.get("span", (0, len(p.points["xy"])))
        for name, (x, y) in zip(p.points["names"], s.image.xy[start:end]):
            if name[0] in ("peak", "tg"):
                c, r = int(x), int(y)
                assert a[r - 2:r + 3, c - 2:c + 3].max() > 0.5, (s.seed, p.panel, name)
                n += 1
    return n


def test_grid_sizes_and_places():
    seen = set()
    for seed in range(12):
        s = make_plot(cfg_with([1, 2], [1, 3]).set("base", noise="low"), seed)
        (rows,), (cols,) = s.runs[KEY].values["rows"], s.runs[KEY].values["cols"]
        assert 1 <= rows <= 2 and 1 <= cols <= 3 and rows * cols >= 2
        assert s.grid == (rows, cols) and [p.panel for p in s.panels] == list(range(rows * cols))
        w, h = s.spec.figsize
        assert s.image.size == (int(w * cols * s.spec.dpi), int(h * rows * s.spec.dpi))  # a plot's size per panel
        boxes = []
        for p in s.panels:  # each panel's box in its cell, row by row: its middle in the cell, boxes apart
            x0, y0, bw, bh = p.geometry["pos"]
            row, col = divmod(p.panel, cols)
            assert col / cols < x0 + bw / 2 < (col + 1) / cols
            assert 1 - (row + 1) / rows < y0 + bh / 2 < 1 - row / rows
            assert all(x0 + bw < u0 or u0 + uw < x0 or y0 + bh < v0 or v0 + vh < y0 for u0, v0, uw, vh in boxes)
            boxes.append((x0, y0, bw, bh))
            assert p.runs[KEY].values == s.runs[KEY].values  # shared: every panel draws the same grid
        assert tops_on_ink(s) >= rows * cols
        seen.add((rows, cols))
    assert len(seen) >= 4


@pytest.mark.parametrize("rows, cols, allowed", [([1, 1], [1, 3], {(1, 2), (1, 3)}),
                                                  ([1, 3], [1, 1], {(2, 1), (3, 1)}),
                                                  ([1, 2], [1, 2], {(1, 2), (2, 1), (2, 2)})])
def test_at_least_two_panels(rows, cols, allowed):
    from dscgen import MUTATORS
    from dscgen.mutator import MutatorRun
    from dscgen.mutators.panels import draw_grid
    settings = load().set(KEY, rows=rows, cols=cols).mutators[KEY]
    counts = Counter(draw_grid(MutatorRun(MUTATORS[KEY], settings, seed)) for seed in range(600))
    assert set(counts) == allowed
    if rows == [1, 2] == cols:  # rows uniform over 1 and 2, then cols over what gives two panels
        assert counts[(1, 2)] == pytest.approx(300, abs=50) and counts[(2, 1)] == pytest.approx(150, abs=40)


def test_rows_of_every_panel(tmp_path):
    cfg = cfg_with([2, 2], [2, 2]).set("base", event=["melting", "crystallization", "glass_transition"])
    out = generate(cfg, 3, 20, tmp_path / "set")
    rows = list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))
    records = [json.loads(line) for line in open(out / "plots.jsonl", encoding="utf-8")]
    assert all(r["grid"] == [2, 2] and len(r["panels"]) == 3 for r in records)
    for seed in range(20, 23):
        s = make_plot(cfg, seed)
        mine = [r for r in rows if int(r["seed"]) == seed]
        assert {int(r["panel"]) for r in mine} == {0, 1, 2, 3}
        for r in mine:
            p = s.panels[int(r["panel"])]
            assert float(r["ax_left"]) == pytest.approx(p.geometry["pos"][0])
            assert float(r["ylim1"]) == pytest.approx(p.geometry["ylim"][1]) and r["units"] == p.knobs["units"]
            kind = "tg" if r["tg_C"] else "peak"
            assert r[f"{kind}_inside_box"] == "True"


def test_one_panel_is_never_drawn():
    for seed in range(4):
        s = make_plot(cfg_with([1, 1], [1, 2]), seed)
        assert len(s.panels) == 2 and s.grid == (1, 2)


def test_limits():
    load().set(KEY, rows=[1, 1], cols=[2, 2])
    with pytest.raises(ConfigError, match="at least two panels"):
        load().set(KEY, rows=[1, 1], cols=[1, 1])
    for name, bad in (("rows", [0, 2]), ("cols", [0, 2]), ("rows", [1.5, 2]), ("cols", [3, 2])):
        with pytest.raises(ConfigError):
            load().set(KEY, **{name: bad})


def test_off_and_base_streams():
    for seed in range(3):
        s, base = make_plot(cfg_with([1, 1], [2, 2]), seed), make_plot(load(), seed)
        assert np.array_equal(s.curves[0].noisy, base.curves[0].noisy) and s.knobs == base.knobs  # panel 0 is the plot
