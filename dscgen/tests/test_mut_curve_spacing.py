"""Item 88, curve-spacing."""
import contextlib
import csv

import numpy as np
import pytest

from dscgen import MUTATORS, ConfigError, generate, load, make_plot
from dscgen.mutator import Mutator

from .test_points import check_scene


def cfg_with(curves=(2, 5), **values):
    cfg = load().only(["curve-count", "curve-spacing"]).set("curve-count", count=list(curves))
    return cfg.set("curve-spacing", **values) if values else cfg


def on_screen(s, anchor):
    """Each curve's chosen point measured on the drawn curves, as a height on the screen (plot units, turned when the
    y axis is inverted), and the largest drawn range."""
    sign = -1 if s.spec.limits["y"].inverted else 1
    left = -1 if s.spec.limits["x"].inverted else 0
    out = []
    for c in s.curves:
        if anchor == "middle":
            out.append((np.nanmax(c.y) + np.nanmin(c.y)) / 2)
        else:
            out.append(c.y_clean[left if anchor == "left end" else -1 - left])
    return sign * np.array(out), max(np.nanmax(c.y) - np.nanmin(c.y) for c in s.curves)


def check_spacing(s):
    v = s.runs["curve-spacing"].values
    (anchor,), (order,), (scope,) = v["anchor"], v["order"], v["scope"]
    n = len(s.curves)
    dist = v["distance"] * (n - 1) if scope == "one for all" else v["distance"]
    assert len(v["distance"]) == (1 if scope == "one for all" else n - 1) and sorted(order) == list(range(n))
    h, R = on_screen(s, anchor)
    h = h[order]  # from the bottom up
    assert np.allclose(np.diff(h), np.array(dist) * R, rtol=1e-9, atol=1e-9 * R), (s.seed, anchor)
    return anchor, scope


def test_each_curve_stands_s_times_the_largest_range_above_the_one_below():
    seen = set()
    for seed in range(24):
        s = make_plot(cfg_with(), seed)
        seen.add(check_spacing(s))
        v = s.runs["curve-spacing"].values
        assert all(0 <= d <= 1.6 for d in v["distance"])
        assert v["range"] == [pytest.approx(max(np.nanmax(c.y) - np.nanmin(c.y) for c in s.curves), rel=1e-12)]
        bottom = s.curves[v["order"][0][0]]
        assert bottom.info["curve-spacing"]["offset"] == [0.0] and bottom.shift == 0  # the lowest stays
        assert s.layout["layout"] == f"spaced by {v['anchor'][0]}"
    assert len(seen) == 6


def test_curves_move_by_their_shift_in_w_per_g():
    for units in ("C_mW", "K_Wg"):  # mW: each curve's own mass scales its shift
        for seed in range(4):
            s = make_plot(cfg_with((3, 4)).set("base", units=units), seed)
            for c in s.curves:
                (offset,) = c.info["curve-spacing"]["offset"]
                assert np.allclose(c.y, s.units.y(c.noisy + c.shift, c.mass_mg))
                assert s.units.y(c.shift, c.mass_mg) - s.units.y(0, c.mass_mg) == pytest.approx(offset, abs=1e-9)


def test_zero_distance_on_an_end_makes_a_common_point():
    for anchor, i in (("left end", 0), ("right end", -1)):
        for seed in range(4):
            s = make_plot(cfg_with((3, 4), distance=[0, 0], anchor=[anchor]), seed)
            ends = [c.y_clean[i] for c in s.curves]
            assert np.allclose(ends, ends[0], rtol=0, atol=1e-9 * max(abs(e) for e in ends))
            assert np.ptp([c.y_clean[-1 - i] for c in s.curves]) > 0  # the other ends spread: a fan


def test_large_distances_stack_curves_apart():
    for seed in range(6):
        s = make_plot(cfg_with((3, 4), distance=[1.05, 1.6], anchor=["middle"]), seed)
        order = s.runs["curve-spacing"].values["order"][0]
        sign = -1 if s.spec.limits["y"].inverted else 1
        for low, high in zip(order, order[1:]):  # the middle 1.05 R or more above: no overlap
            assert np.nanmin(sign * s.curves[high].y) > np.nanmax(sign * s.curves[low].y)


def _flip(scene, m):
    """A stand-in for a sign change of the printed numbers (item 50): it wraps the placement rule set before it, then
    turns every y_map and inverts the y axis, so the drawing keeps its look."""
    old = scene.rules.place_vertically

    def rule(scene):
        name = old(scene)
        for c in scene.curves:
            c.y_map = (lambda f: lambda v: -f(v))(c.y_map)
        scene.spec.limits["y"].inverted = True
        return name
    scene.rules.place_vertically = rule


def _flip_first(scene, m):
    """The same sign change made at the layout stage, before any placement: y_map wrapped, the y axis inverted."""
    for c in scene.curves:
        c.y_map = (lambda f: lambda v: -f(v))(c.y_map)
    scene.spec.limits["y"].inverted = True


@contextlib.contextmanager
def with_mutators(*mutators):
    cfg = load()
    for m in mutators:
        MUTATORS[m.key] = m
    try:
        yield cfg.update({"mutators": {m.key: {"on": True, "p": 1} for m in mutators}})
    finally:
        for m in mutators:
            MUTATORS.pop(m.key)


def test_the_screen_order_holds_under_changes_of_the_printed_numbers():
    for flip in (Mutator(9905, "test-flip", "layout", {}, _flip), Mutator(9906, "test-flip", "layout", {}, _flip_first)):
        with with_mutators(flip) as cfg:
            cfg = cfg.set("curve-count", on=True, count=[3, 5]).set("curve-spacing", on=True)
            for seed in range(6):
                s = make_plot(cfg, seed)
                base = make_plot(cfg.set("test-flip", on=False), seed)
                assert s.spec.limits["y"].inverted and check_spacing(s) == check_spacing(base)
                for a, b in zip(s.curves, base.curves):  # the same places, printed with the other sign
                    assert np.allclose(a.y, -b.y) and a.shift == b.shift
    cfg = load().only(["curve-count", "curve-spacing", "signal-strength"]).set("curve-count", count=[3, 5])
    for seed in range(6):  # item 8's factor on the placed curves: the spacing in shares of the range holds
        check_spacing(make_plot(cfg, seed))


def test_the_layout_column(tmp_path):
    out = generate(cfg_with((2, 3)), 6, 50, tmp_path / "set")
    rows = list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))
    assert rows and all(r["layout"].startswith("spaced by ") for r in rows)


def test_one_curve_is_not_changed():
    for seed in range(4):
        s = make_plot(cfg_with((1, 1)), seed)
        assert s.output == make_plot(load(), seed).output and s.runs["curve-spacing"].values == {}


def _x_inverted(scene, m):
    scene.spec.limits["x"].inverted = True


def test_the_left_end_is_the_left_end_on_the_screen():
    with with_mutators(Mutator(9901, "test-x-inverted", "layout", {}, _x_inverted)) as cfg:
        cfg = cfg.set("curve-count", on=True, count=[3, 3]).set("curve-spacing", on=True, distance=[0, 0],
                                                                anchor=["left end"])
        for seed in range(3):
            s = make_plot(cfg, seed)
            ends = [c.y_clean[-1] for c in s.curves]  # the highest temperature is on the left
            assert np.allclose(ends, ends[0], rtol=0, atol=1e-9 * max(abs(e) for e in ends))


def test_points_are_on_the_drawn_lines():
    cfg = cfg_with((2, 4)).set("base", noise="low")
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(8)) >= 16


def test_limits():
    with pytest.raises(ConfigError, match="below the limit"):
        cfg_with(distance=[-0.1, 1])
    with pytest.raises(ConfigError, match="A = 1 > B = 0.5"):
        cfg_with(distance=[1, 0.5])
    with pytest.raises(ConfigError, match="not among the options"):
        cfg_with(anchor=["top"])
    with pytest.raises(ConfigError, match="not among the options"):
        cfg_with(scope=["per curve"])
    cfg_with(distance=[0, 0])  # 0 ≤ A ≤ B
