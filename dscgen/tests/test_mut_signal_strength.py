"""Item 8, signal-strength; and the placement items 5-8 on together with event-number and curve-count."""
import csv
import io
import json

import numpy as np
import pytest
from matplotlib.colors import to_rgb
from PIL import Image

from dscgen import ConfigError, generate, load, make_plot

from .helpers import ink

TEMPERATURES = ("onset_C", "peak_C", "tg_C", "T_start_C", "xlim0", "xlim1")
PLOT_UNITS = ("event_y", "ylim0", "ylim1")


def cfg_with(factor, keys=("signal-strength",)):
    return load().only(list(keys)).set("signal-strength", factor=factor)


def read_rows(out):
    return list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))


def factors(out):
    return {rec["seed"]: rec["mutators"]["signal-strength"]["factor"][0]
            for rec in map(json.loads, open(out / "plots.jsonl", encoding="utf-8"))}


def tops_on_ink(image, points):
    """How many of the pixel points (x, y, color of their curve) lie within 2 px of at least half the ink of that color
    (light shades of the close colors have little ink); image: PNG bytes or a path."""
    a = ink(Image.open(io.BytesIO(image) if isinstance(image, bytes) else image))
    for x, y, color in points:
        col, row = int(np.floor(x)), int(np.floor(y))
        full = 1 - min(to_rgb(color))
        assert a[max(row - 2, 0):row + 3, max(col - 2, 0):col + 3].max() > 0.5 * full, (x, y, color)
    return len(points)


def test_right_answers_follow_the_drawn_curves(tmp_path):
    """ΔH, event_y and the vertical limits are Ω times the plot's without the mutator; temperatures stay."""
    keys = ("signal-strength", "event-number", "curve-count")
    cfg = cfg_with([0.05, 12], keys).set("event-number", count=[1, 3]).set("curve-count", count=[1, 3])
    plain = generate(cfg.set("signal-strength", on=False), 16, 500, tmp_path / "plain")
    scaled = generate(cfg, 16, 500, tmp_path / "scaled")
    omega = factors(scaled)
    assert all(0.05 <= f <= 12 for f in omega.values())
    a, b = read_rows(plain), read_rows(scaled)
    assert len(a) == len(b) > 16
    seen_dh = 0
    for r0, r1 in zip(a, b):
        f = omega[int(r1["seed"])]
        assert (r0["seed"], r0["curve"], r0["event_number"]) == (r1["seed"], r1["curve"], r1["event_number"])
        for k in TEMPERATURES:
            assert r0[k] == r1[k], k
        for k in PLOT_UNITS:
            assert float(r1[k]) == pytest.approx(f * float(r0[k]), rel=1e-9), k
        if r0["dH"]:
            assert float(r1["dH"]) == pytest.approx(f * float(r0["dH"]), rel=1e-12)
            seen_dh += 1
        else:
            assert r1["dH"] == ""
    assert seen_dh > 5


def test_curves_events_baseline_and_noise_scale_together():
    for seed in range(6):
        s, base = make_plot(cfg_with([0.05, 12]), seed), make_plot(load(), seed)
        (f,) = s.runs["signal-strength"].values["factor"]
        (c,), (b,) = s.curves, base.curves
        assert np.array_equal(c.x, b.x)
        assert np.allclose(c.y, f * b.y, rtol=1e-12, atol=0) and np.allclose(c.y_clean, f * b.y_clean, rtol=1e-12)
        assert np.array_equal(c.noisy, b.noisy)  # W/g as drawn by the generator; Ω acts on the way to plot units


def test_a_factor_of_one_is_the_base_plot():
    for seed in range(3):
        assert make_plot(cfg_with([1, 1]), seed).output == make_plot(load(), seed).output


def test_points_on_ink_at_the_ends_of_the_interval():
    for f in (0.05, 12):
        for seed in range(4):
            s = make_plot(cfg_with([f, f]).set("base", noise="low"), seed)
            points = [(x, y, s.curves[0].color) for (kind, *_), (x, y) in zip(s.points["names"], s.image.xy)
                      if kind in ("peak", "tg")]
            assert tops_on_ink(s.output, points) == 1


def test_limits():
    for bad in (0, [0, 1], [-1, 2], [3, 2]):
        with pytest.raises(ConfigError):
            cfg_with(bad)
    for good in ([1e-6, 1e-6], [1e6, 1e6]):
        assert make_plot(cfg_with(good), 0).runs["signal-strength"].values["factor"] == good[:1]


def test_items_5_to_8_with_event_number_and_curve_count(tmp_path):
    keys = ["event-gap", "event-shift", "height-ratio", "signal-strength", "event-number", "curve-count"]
    cfg = load().only(keys).set("base", noise="low")
    out = generate(cfg, 12, 700, tmp_path / "set")  # any failure other than PlotFailed would stop the run
    failed = list(csv.DictReader(open(out / "failed.csv", encoding="utf-8")))
    assert all("found no places" in f["reason"] for f in failed) and len(failed) < 3
    records = [json.loads(line) for line in open(out / "plots.jsonl", encoding="utf-8")]
    rows = read_rows(out)
    assert len(records) + len(failed) == 12 and rows
    for rec in records:
        assert set(rec["mutators"]) == set(keys) and all(m["applied"] for m in rec["mutators"].values())
        mine = [r for r in rows if int(r["seed"]) == rec["seed"]]
        points = [(float(r[f"{k}_x"]), float(r[f"{k}_y"]), r["color"]) for r in mine for k in ("peak", "tg")
                  if r[f"{k}_x"]]
        assert tops_on_ink(out / rec["path"], points) == len(mine)
