"""Item 53, right-scale."""
import contextlib
import csv

import numpy as np
import pytest

from dscgen import MUTATORS, ConfigError, generate, load, make_plot
from dscgen.mutator import Mutator

from .test_points import check_scene

KEY = "right-scale"


def cfg_with(curves=(2, 5), **values):
    cfg = load().only([KEY, "curve-count"]).set("curve-count", count=list(curves))
    return cfg.set(KEY, **values) if values else cfg


def keep(scene, m):
    """The texts and spines the test reads, after the layout: in scene.info."""
    def read(scene, fig, axes):
        r = fig.canvas.get_renderer()
        frac = lambda box: [float(box.x0 / fig.bbox.width), float(box.x1 / fig.bbox.width)]  # noqa: E731
        info = scene.info
        info["main_label"] = axes["main"].get_ylabel()
        info["main_right_ticks"] = any(t.tick2line.get_visible() for t in axes["main"].yaxis.get_major_ticks())
        if "right" in axes:
            right = axes["right"]
            info["right_label"] = right.get_ylabel()
            info["right_spine"] = right.spines["right"].get_position()
            info["right_box"] = frac(right.yaxis.get_tightbbox(r))  # numbers and label, placed as drawn
        if "other" in axes:
            info["other_box"] = frac(axes["other"].yaxis.get_tightbbox(r))
    scene.on("draw_final", read)


def other_scale(scene, m):
    """Another scale on the right, with numbers and a label, made before the right scale is placed."""
    def make(scene, fig, axes):
        other = scene.register_axes("other", axes["main"].twinx(), rows=False)
        other.set_ylim(-1000, 1000)
        other.set_ylabel("Mass loss (%)")
    scene.on("draw_axes", make)


def invert(scene, m):
    scene.spec.limits["y"].inverted = True


PROBES = [Mutator(9531, "t53-keep", "draw", {}, keep), Mutator(9532, "t53-other", "draw", {}, other_scale),
          Mutator(9533, "t53-invert", "layout", {}, invert)]


@contextlib.contextmanager
def probes(cfg):
    for m in PROBES:
        MUTATORS[m.key] = m
    try:
        yield cfg.update({"mutators": {m.key: {"on": False, "p": 1} for m in PROBES}})
    finally:
        for m in PROBES:
            MUTATORS.pop(m.key, None)


def right_range(s):
    """Lowest and highest value of every line of the curves on the right scale."""
    on = sorted({line.curve for line in s.spec.lines if line.axes == "right"})
    ys = np.concatenate([np.asarray(line.y, float) for i in on for line in s.curves[i].lines])
    return on, float(np.nanmin(ys)), float(np.nanmax(ys))


def test_the_curves_take_the_share_at_the_place():
    seen = set()
    for seed in range(20):
        s = make_plot(cfg_with(), seed)
        v = s.runs[KEY].values
        n = len(s.curves)
        (count,), (chosen,), (share,), (place,) = v["count"], v["curves"], v["share"], v["place"]
        assert 0.3 <= share <= 0.9 and 0 <= place <= 1 and 1 <= count <= min(2, n - 1)  # one curve stays left
        assert len(chosen) == count and set(chosen) <= set(range(n))
        on, low, high = right_range(s)
        assert on == chosen
        assert {line.curve for line in s.spec.lines if line.axes == "main"} == set(range(n)) - set(chosen)
        y0, y1 = s.geometry["axes"]["right"]["ylim"]
        assert (high - low) / (y1 - y0) == pytest.approx(share, rel=1e-9)  # the share of the frame's height
        assert (low - y0) / (y1 - y0) == pytest.approx(place * (1 - share), abs=1e-9)  # its place from the bottom
        assert s.geometry["axes"]["right"]["pos"] == s.geometry["axes"]["main"]["pos"]  # on the main box
        seen.add(len(chosen))
    assert seen == {1, 2}


def test_edges_of_the_limits():
    for share, place in ((1, 0), (1, 1), (0.3, 0), (0.3, 1)):
        for seed in range(2):
            s = make_plot(cfg_with(share=share, place=place), seed)
            _, low, high = right_range(s)
            y0, y1 = s.geometry["axes"]["right"]["ylim"]
            bottom, top = (low - y0) / (y1 - y0), (high - y0) / (y1 - y0)
            assert bottom == pytest.approx(place * (1 - share), abs=1e-9)
            assert top == pytest.approx(place * (1 - share) + share, abs=1e-9)
            assert -1e-9 <= bottom and top <= 1 + 1e-9  # wholly inside the frame


def test_an_inverted_axis_keeps_the_place_on_the_screen():
    with probes(load()) as cfg:
        cfg = cfg.only([KEY, "curve-count", "t53-invert"]).set("curve-count", count=[2, 3])
        for seed in range(4):
            s = make_plot(cfg, seed)
            (share,), (place,) = s.runs[KEY].values["share"], s.runs[KEY].values["place"]
            _, low, high = right_range(s)
            y0, y1 = s.geometry["axes"]["right"]["ylim"]  # y0: the value at the bottom of the frame
            assert y0 > y1
            assert (y0 - high) / (y0 - y1) == pytest.approx(place * (1 - share), abs=1e-9)
            assert (y0 - low) / (y0 - y1) == pytest.approx(place * (1 - share) + share, abs=1e-9)


@pytest.mark.parametrize("count, used", [([1, 5], {1, 2}), ([3, 5], {2}), ([1, 1], {1})])
def test_the_count_is_drawn_from_the_interval_cut_to_leave_a_curve(count, used):
    """Three curves: counts from [min(A, 2), min(B, 2)], each equally often, the record holding the count used."""
    seen = []
    for seed in range(40):
        s = make_plot(cfg_with(curves=(3, 3), count=count), seed)
        (k,), (chosen,) = s.runs[KEY].values["count"], s.runs[KEY].values["curves"]
        assert len(chosen) == k
        seen.append(k)
    assert set(seen) == used
    if used == {1, 2}:
        assert abs(seen.count(1) - seen.count(2)) <= 12  # not piled up on 2: 40 draws, sd of the difference 6.3


def test_with_breaks_in_the_lines():
    """Item 29 pins each line's limits on its axes at draw_axes: the right axes exists by then, and keeps the share
    of the whole curves."""
    cfg = load().only([KEY, "line-breaks", "curve-count"]).set("curve-count", count=[2, 4])
    for seed in range(5):
        s = make_plot(cfg, seed)
        (share,), (place,) = s.runs[KEY].values["share"], s.runs[KEY].values["place"]
        _, low, high = right_range(s)
        y0, y1 = s.geometry["axes"]["right"]["ylim"]
        assert (high - low) / (y1 - y0) == pytest.approx(share, rel=1e-9)
        assert (low - y0) / (y1 - y0) == pytest.approx(place * (1 - share), abs=1e-9)
        assert any(np.isnan(line.y).any() for line in s.spec.lines if line.axes == "right")  # the drawn line is cut


def test_one_curve_has_no_right_scale():
    for seed in range(4):
        s = make_plot(cfg_with(curves=(1, 1)), seed)
        assert s.output == make_plot(load(), seed).output and "right" not in s.geometry["axes"]
        assert s.runs[KEY].values == {}


def test_rows_carry_the_right_axes(tmp_path):
    cfg = cfg_with().set("base", noise="low")
    out = generate(cfg, 8, 40, tmp_path / "set")
    rows = list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))
    right = 0
    for seed in range(40, 48):
        s = make_plot(cfg, seed)
        chosen = s.runs[KEY].values["curves"][0]
        g = s.geometry["axes"]
        for r in (r for r in rows if int(r["seed"]) == seed):
            axis = "right" if int(r["curve"]) in chosen else "main"
            right += axis == "right"
            assert r["axis"] == axis and r["panel"] == "0"
            assert (float(r["ylim0"]), float(r["ylim1"])) == pytest.approx(g[axis]["ylim"], rel=1e-12)
            assert float(r["ax_left"]) == pytest.approx(g[axis]["pos"][0])
            kind = "tg" if r["tg_C"] else "peak"
            y0, y1 = (float(r["ylim0"]), float(r["ylim1"]))
            top, bottom = float(r["box_tl_y"]), float(r["box_bl_y"])
            want = bottom - (float(r["event_y"]) - y0) / (y1 - y0) * (bottom - top)  # the pixel from the columns
            assert float(r[f"{kind}_y"]) == pytest.approx(want, abs=1e-6)
            assert r[f"{kind}_inside_box"] == "True"
        assert check_scene(s) > 0  # tops on the drawn ink, the right scale's curves too
    assert right >= 8


def test_the_label_uses_the_left_name_and_unit_without_exo_and_has_its_own_ticks():
    with probes(load()) as cfg:
        cfg = cfg.only([KEY, "curve-count", "t53-keep"]).set("curve-count", count=[2, 3])
        styles = set()
        for seed in range(8):
            s = make_plot(cfg, seed)
            assert s.info["right_label"] != ""
            assert s.info["main_label"] == s.info["right_label"] + ", " + s.spec.ylabel.exo
            assert not s.info["main_right_ticks"]  # the frame's right side shows the right scale's ticks only
            assert s.info["right_spine"] == ("outward", 0.0)
            assert s.info["right_box"][1] <= 1.0  # inside the figure
            styles.add(s.knobs["style"])
        assert len(styles) > 1


def test_hidden_name_and_unit_leave_no_right_label_even_when_left_keeps_exo():
    with probes(load()) as cfg:
        cfg = cfg.only([KEY, "curve-count", "t53-keep", "y-title-visible", "letter-case"])
        cfg = cfg.set("curve-count", count=2).set("y-title-visible", shown="nothing")
        s = make_plot(cfg, 0)
        assert s.info["right_label"] == ""
        assert "EXO" in s.info["main_label"]


def test_it_stands_beyond_a_scale_already_on_the_right():
    with probes(load()) as cfg:
        cfg = cfg.only([KEY, "curve-count", "t53-keep", "t53-other"]).set("curve-count", count=[2, 3])
        for seed in range(6):
            s = make_plot(cfg, seed)
            kind, points = s.info["right_spine"]
            assert kind == "outward" and points > 0 and s.runs[KEY].values["outward_pt"] == [points]
            assert s.info["right_box"][0] > s.info["other_box"][1]  # its numbers start past the other scale
            assert s.info["right_box"][1] <= 1.0
            assert check_scene(s) > 0


def test_other_draws_stay():
    for seed in range(4):
        a = make_plot(load().only(["curve-count"]).set("curve-count", count=[2, 4]), seed)
        b = make_plot(cfg_with(curves=(2, 4)), seed)
        assert a.knobs == b.knobs and [c.mass_mg for c in a.curves] == [c.mass_mg for c in b.curves]
        assert all(np.array_equal(c.y, d.y) for c, d in zip(a.curves, b.curves))  # the curves' numbers stay
        assert a.geometry["axes"]["main"]["pos"] != b.geometry["axes"]["main"]["pos"]  # room made for the scale


def test_limits():
    load().set(KEY, count=[1, 1], share=[1, 1], place=[0, 1])
    for name, bad in (("count", [0, 2]), ("count", [1.5, 2]), ("share", [0, 0.5]), ("share", [0.5, 1.1]),
                      ("place", [-0.1, 0.5]), ("place", [0.5, 1.2])):
        with pytest.raises(ConfigError):
            load().set(KEY, **{name: bad})
    with pytest.raises(ConfigError, match="A = 0.8 > B = 0.4"):
        load().set(KEY, share=[0.8, 0.4])
