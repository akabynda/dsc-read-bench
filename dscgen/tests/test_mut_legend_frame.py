"""Item 104, legend-frame; and items 88 to 104 all on, with several curves and events."""
import csv
import io
import json
import math

import pytest
from matplotlib.colors import to_hex, to_rgb, to_rgba
from PIL import Image

from dscgen import ConfigError, PlotFailed, generate, load, make_plot

from .helpers import ink
from .test_points import ink_near


def cfg_with(curves=(1, 5), names=("legend",), **values):
    cfg = load().only(["curve-count", "name-place", "legend-frame"]).set("curve-count", count=list(curves))
    cfg = cfg.set("name-place", place=list(names))
    return cfg.set("legend-frame", **values) if values else cfg


def test_frames_and_corners():
    seen = set()
    for seed in range(16):
        s = make_plot(cfg_with(), seed)
        v = s.runs["legend-frame"].values
        (frame,), (corners,) = v["frame"], v["corners"]
        patch = s.curves[0].handle.axes.get_legend().get_frame()  # a lone curve's legend too
        base = make_plot(cfg_with().set("legend-frame", on=False), seed).curves[0].handle.axes.get_legend().get_frame()
        assert patch.get_visible() == (frame != "none")
        if frame != "none":
            assert to_hex(patch.get_edgecolor()) == {"thin gray": "#808080", "thin black": "#000000"}[frame]
            assert patch.get_linewidth() == 0.8
            assert to_rgba(patch.get_edgecolor())[3] == 1  # the line opaque, not at framealpha
            assert to_rgba(patch.get_facecolor()) == to_rgba(base.get_facecolor())  # the face as in the base
            assert to_rgba(base.get_facecolor())[3] == 0.8
        assert type(patch.get_boxstyle()).__name__ == {"square": "Square", "rounded": "Round"}[corners]
        seen.add((frame, corners))
    assert len(seen) == 6


def test_a_plot_without_a_legend_is_not_changed():
    for seed in range(4):
        cfg = cfg_with((3, 3), names=["outside right"])
        assert make_plot(cfg, seed).output == make_plot(cfg.set("legend-frame", on=False), seed).output


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        cfg_with(frame=["thick red"])
    with pytest.raises(ConfigError, match="not among the options"):
        cfg_with(corners=["cut"])


# ---------------------------------------------------------------- items 88 to 104 together

MINE = ["curve-spacing", "curve-colors", "curve-dash", "curve-thickness", "markers", "name-place", "name-text",
        "name-results", "names-heading", "name-color", "legend-place", "legend-frame"]
GAPS = {"-": 0.0, "--": 1.6, ":": 1.65, "-.": 1.6}  # the longest gap of matplotlib's patterns, in line widths


def check_points(s):
    """Peak and Tg points on ink of their curve: within a radius that covers half the curve's longest dash gap
    (gaps grow with the width), ink of at least 0.4 of the curve color's (pale, gray and thin lines have less)."""
    a = ink(Image.open(io.BytesIO(s.output)))
    n = 0
    for name, (x, y) in zip(s.points["names"], s.image.xy):
        if name[0] in ("peak", "tg"):
            h = s.curves[name[1]].handle
            gap_px = GAPS[h.get_linestyle()] * h.get_linewidth() * 150 / 72
            r = 2 + math.ceil(gap_px / 2)
            assert ink_near(a, x, y, r) >= 0.4 * (1 - min(to_rgb(h.get_color()))), (s.seed, name, r)
            n += 1
    return n


def test_all_on_with_several_curves_and_events(tmp_path):
    cfg = load().only(MINE + ["event-number", "curve-count"]).set("base", noise="low")
    out = generate(cfg, 16, 500, tmp_path / "set")
    failed = list(csv.DictReader(open(out / "failed.csv", encoding="utf-8"))) if (out / "failed.csv").exists() else []
    records = [json.loads(line) for line in open(out / "plots.jsonl", encoding="utf-8")]
    assert len(records) + len(failed) == 16 and len(records) >= 12  # names that cannot be kept apart: skipped
    rows = list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))
    checked = 0
    for rec in records:
        s = make_plot(cfg, rec["seed"])
        checked += check_points(s)
        for r in (r for r in rows if int(r["seed"]) == rec["seed"]):
            c = s.curves[int(r["curve"])]
            assert r["color"] == to_hex(c.handle.get_color())
            assert r["label"] == c.label and (c.label in ("", c.name))
    assert checked > 20
    for seed in (int(f["seed"]) for f in failed):
        with pytest.raises(PlotFailed):
            make_plot(cfg, seed)
