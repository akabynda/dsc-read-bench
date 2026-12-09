"""Item 149, proportions; and the ten look items (136-149) together with event-number and curve-count."""
import contextlib
import csv
import io
import warnings

import numpy as np
import pytest
from PIL import Image

from dscgen import MUTATORS, ConfigError, PlotFailed, generate, load, make_plot
from dscgen.mutator import Mutator

from .helpers import ink
from .test_points import check_scene, ink_near

AREA = {"plain": 7 * 4.5, "printout": 8 * 5, "report": 9 * 4}
LOOK = ("frame-sides", "axis-thickness", "axis-color", "grid-lines", "grid-style", "font-family", "font-size",
        "font-weight", "italic", "proportions")


@contextlib.contextmanager
def probed(cfg):
    """cfg with a test mutator that notes the figure size in inches at draw_final, after the others' hooks."""
    def read(scene, fig, axes):
        scene.info["inches"] = tuple(fig.get_size_inches())
    probe = Mutator(9149, "probe-149", "draw", {}, lambda scene, m: scene.on("draw_final", read))
    MUTATORS[probe.key] = probe
    try:
        yield cfg.update({"mutators": {probe.key: {"on": True, "p": 1}}})
    finally:
        MUTATORS.pop(probe.key, None)


def cfg_with(ratio):
    return load().only(["proportions"]).set("proportions", ratio=ratio)


def test_the_ratio_is_drawn_and_the_area_is_the_looks():
    with probed(cfg_with([0.75, 2.6])) as cfg:
        ratios = []
        for seed in range(12):
            s = make_plot(cfg, seed)
            (ratio,) = s.runs["proportions"].values["ratio"]
            w, h = s.info["inches"]
            assert 0.75 <= ratio <= 2.6
            assert w / h == pytest.approx(ratio, rel=1e-12)
            assert w * h == pytest.approx(AREA[s.knobs["style"]], rel=1e-12)
            assert s.geometry["size"] == [int(w * 150 + 1e-8), int(h * 150 + 1e-8)] and s.image.size == tuple(
                s.geometry["size"])
            ratios.append(ratio)
        assert min(ratios) < 1.2 < 1.6 < max(ratios)  # tall, square and wide ones


@pytest.mark.parametrize("ratio", [1.0, 0.75, 2.6])
def test_fixed_ratios(ratio):
    with probed(cfg_with([ratio, ratio])) as cfg:
        for seed in range(3):
            s = make_plot(cfg, seed)
            w, h = s.info["inches"]
            assert (w / h, w * h) == pytest.approx((ratio, AREA[s.knobs["style"]]), rel=1e-12)
            assert (w == pytest.approx(h)) == (ratio == 1.0)


def test_label_columns_and_pixel_points_follow_the_figure(tmp_path):
    out = generate(cfg_with([0.8, 2.4]).set("base", noise="low"), 8, 20, tmp_path / "set")
    rows = list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))
    assert len(rows) == 8
    for r in rows:
        W, H = int(r["W"]), int(r["H"])
        assert (int(r["img_W"]), int(r["img_H"])) == (W, H)
        assert 0 < float(r["box_tr_x"]) < W and 0 < float(r["box_bl_y"]) < H
    for seed in range(20, 28):
        check_scene(make_plot(cfg_with([0.8, 2.4]).set("base", noise="low"), seed))  # points on the drawn line


def test_a_wide_or_tall_figure_keeps_its_texts_inside():
    """tight_layout runs on the new size: the title and labels stay inside the figure."""
    for ratio in (0.75, 2.6):
        with probed(cfg_with([ratio, ratio])) as cfg:
            s = make_plot(cfg, 1)
            a = ink(Image.open(io.BytesIO(s.output)))
            assert a[:2].max() < 0.2 and a[-2:].max() < 0.2 and a[:, :2].max() < 0.2 and a[:, -2:].max() < 0.2


def test_limits():
    with pytest.raises(ConfigError, match="below the limit"):
        cfg_with([0, 1])
    with pytest.raises(ConfigError, match="below the limit"):
        cfg_with([-1, 1])
    with pytest.raises(ConfigError, match="A = 3 > B = 2"):
        cfg_with([3, 2])


def all_look_cfg(curves=(1, 5)):
    cfg = load().only([*LOOK, "event-number", "curve-count"]).set("curve-count", count=list(curves))
    return cfg.set("base", noise="low")


def test_the_ten_look_items_with_event_number_and_curve_count(tmp_path):
    cfg = all_look_cfg()
    made = on_ink = 0
    for seed in range(12):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")  # no missing glyph, no unknown font, no layout warning
                s = make_plot(cfg, seed)
        except PlotFailed:
            continue
        made += 1
        a = ink(Image.open(io.BytesIO(s.output)))
        for (kind, *_), (x, y) in zip(s.points["names"], s.image.xy):
            if kind in ("peak", "tg"):
                assert ink_near(a, x, y, r=3) > 0.3, (seed, kind, x, y)
                on_ink += 1
    assert made >= 10 and on_ink > 12
    out = generate(cfg, 10, 100, tmp_path / "set")  # the whole run: files, labels and records
    assert (out / "labels.csv").exists() and (out / "plots.jsonl").exists()
    failed = (out / "failed.csv").read_text(encoding="utf-8").strip().splitlines() if (
        out / "failed.csv").exists() else []
    assert len(failed) <= 3  # a header and at most two plots that could not be made
    assert np.all([r["seed"] for r in csv.DictReader(open(out / "labels.csv", encoding="utf-8"))])
