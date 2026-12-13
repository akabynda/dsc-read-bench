"""Item 62, strips."""
import contextlib
import csv

import numpy as np
import pytest

from dscgen import MUTATORS, ConfigError, generate, load, make_plot
from dscgen.mutator import Mutator

from .helpers_labels import label_rows
from .test_points import check_scene

KEY = "strips"


def cfg_with(scales=("one scale", "own scales"), curves=(2, 5), cfg=None, extra=()):
    cfg = (cfg or load()).only([KEY, "curve-count", *extra])
    return cfg.set("curve-count", count=list(curves)).set(KEY, scales=list(scales))


def keep(scene, m):
    """After the layout: boxes (pixels) of each strip, its numbers and the main label."""
    def read(scene, fig, axes):
        r = fig.canvas.get_renderer()
        out = {}
        for name, ax in axes.items():
            box = ax.get_window_extent(r)
            ax.yaxis.get_tightbbox(r)  # numbers and label placed as drawn
            numbers = [t.get_window_extent(r) for t in ax.get_yticklabels() if t.get_text() and t.get_visible()]
            out[name] = {"box": (box.y0, box.y1, box.x0), "numbers": [(b.x0, b.x1, b.y0, b.y1) for b in numbers],
                         "label": ax.get_ylabel()}
        label = axes["main"].yaxis.label.get_window_extent(r)
        scene.info["axes"] = out
        scene.info["label"] = (label.x0, label.x1, (label.y0 + label.y1) / 2)
    scene.on("draw_final", read)


def invert(scene, m):
    scene.spec.limits["y"].inverted = True


PROBES = {"t93-keep": Mutator(9931, "t93-keep", "draw", {}, keep),
          "t93-invert": Mutator(9932, "t93-invert", "layout", {}, invert)}


@contextlib.contextmanager
def probes():
    cfg = load()  # the protocol has no section for the probes: read it before they are registered
    for m in PROBES.values():
        MUTATORS[m.key] = m
    try:
        yield cfg.update({"mutators": {k: {"on": False, "p": 1} for k in PROBES}})
    finally:
        for k in PROBES:
            MUTATORS.pop(k, None)


def ranges(s):
    """Lowest and highest value of every line of each curve, as drawn."""
    return [(min(np.nanmin(line.y) for line in c.lines), max(np.nanmax(line.y) for line in c.lines)) for c in s.curves]


def strips_of(s):
    g = s.geometry["axes"]
    return [g[f"strip {b}"] for b in range(len(s.curves))]


def test_one_strip_per_curve_of_equal_height_in_a_random_order():
    orders = set()
    for seed in range(12):
        s = make_plot(cfg_with(), seed)
        n = len(s.curves)
        bands = s.runs[KEY].values["bands"][0]
        assert sorted(bands) == list(range(n)) and sorted(s.runs[KEY].values["levels"][0]) == list(range(n))
        assert set(s.geometry["axes"]) == {"main"} | {f"strip {b}" for b in range(n)}
        x0, y0, w, h = s.geometry["axes"]["main"]["pos"]
        for b, g in enumerate(strips_of(s)):  # the strips tile the frame, bottom up, in equal heights
            assert g["pos"] == pytest.approx((x0, y0 + b * h / n, w, h / n), abs=1e-12)
            assert g["xlim"] == s.geometry["axes"]["main"]["xlim"]  # the temperature axis is shared
        for line in s.spec.lines:
            assert line.axes == f"strip {bands[line.curve]}"
        assert s.layout["layout"] == "strips"
        orders.add(tuple(bands))
    assert len(orders) > 6


def test_one_scale_is_cut_into_pieces_whose_numbers_continue():
    for seed in range(10):
        s = make_plot(cfg_with(["one scale"]), seed)
        bands, levels = s.runs[KEY].values["bands"][0], s.runs[KEY].values["levels"][0]
        assert bands == levels  # stacked in the order of the levels
        lims = [g["ylim"] for g in strips_of(s)]
        span = lims[0][1] - lims[0][0]
        for (a0, a1), (b0, b1) in zip(lims, lims[1:]):
            assert b0 == pytest.approx(a1, abs=1e-9 * span) and b1 - b0 == pytest.approx(span, rel=1e-9)
        widest = 0.0
        for c, (lo, hi) in zip(s.curves, ranges(s)):  # each curve wholly in its piece, the widest with 5 % margins
            y0, y1 = lims[bands[c.index]]
            assert y0 < lo and hi < y1
            widest = max(widest, (hi - lo) / span)
        assert widest == pytest.approx(1 / 1.1, rel=1e-9)
        bottom = levels.index(0)  # the bottom curve stays where it was drawn
        assert s.curves[bottom].info[KEY]["offset"] == [0.0]


def test_own_scales_keep_each_curves_numbers():
    for seed in range(10):
        s = make_plot(cfg_with(["own scales"]), seed)
        bands = s.runs[KEY].values["bands"][0]
        assert bands == s.runs[KEY].values["levels"][0]
        for c, (lo, hi) in zip(s.curves, ranges(s)):
            assert np.array_equal(c.y, s.units.y(c.noisy, c.mass_mg))  # its own numbers, not moved
            y0, y1 = strips_of(s)[bands[c.index]]["ylim"]
            assert (y0, y1) == pytest.approx((lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)), rel=1e-9)


def test_an_inverted_axis_keeps_the_numbers_running_on():
    with probes() as cfg:
        cfg = cfg_with(["one scale"], cfg=cfg, extra=["t93-invert"])
        for seed in range(5):
            s = make_plot(cfg, seed)
            lims = [g["ylim"] for g in strips_of(s)]
            assert all(y0 > y1 for y0, y1 in lims)  # numbers grow downward in every strip
            for (a0, a1), (b0, b1) in zip(lims, lims[1:]):  # and on up the screen, strip after strip
                assert b0 == pytest.approx(a1)
            bands = s.runs[KEY].values["bands"][0]
            for c, (lo, hi) in zip(s.curves, ranges(s)):
                y0, y1 = lims[bands[c.index]]
                assert y1 < lo and hi < y0


def test_one_label_and_numbers_inside_their_strips():
    with probes() as cfg:
        cfg = cfg_with(curves=(2, 15), cfg=cfg, extra=["t93-keep"])
        numbers = 0
        for seed in range(10):
            s = make_plot(cfg, seed)
            info = s.info["axes"]
            n = len(s.curves)
            bottom, top, left = info["main"]["box"]
            x0, x1, middle = s.info["label"]
            assert middle == pytest.approx((bottom + top) / 2, abs=1)  # one label for the whole height
            for b in range(n):
                strip = info[f"strip {b}"]
                assert strip["label"] == ""
                lo, hi, _ = strip["box"]
                for nx0, nx1, ny0, ny1 in strip["numbers"]:
                    assert lo - 0.5 <= ny0 and ny1 <= hi + 0.5, (seed, b)  # inside the strip: none meet
                    assert x1 < nx0  # the label is left of every strip's numbers
                    numbers += 1
            assert info["main"]["numbers"] == []  # the main axes shows none of its own
        assert numbers > 20


def test_rows_carry_each_strips_axes(tmp_path):
    cfg = cfg_with().set("base", noise="low")
    out = generate(cfg, 8, 70, tmp_path / "set")
    rows = list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))
    for seed in range(70, 78):
        s = make_plot(cfg, seed)
        bands = s.runs[KEY].values["bands"][0]
        pts = dict(zip(s.points["names"], s.image.xy))
        for r in (r for r in rows if int(r["seed"]) == seed):
            name = f"strip {bands[int(r['curve'])]}"
            g = s.geometry["axes"][name]
            assert r["axis"] == name and r["panel"] == "0" and r["layout"] == "strips"
            assert (float(r["ylim0"]), float(r["ylim1"])) == pytest.approx(g["ylim"], rel=1e-12)
            assert float(r["ax_bottom"]) == pytest.approx(g["pos"][1])
            assert (float(r["box_bl_x"]), float(r["box_bl_y"])) == pytest.approx(pts[("box_bl", name)])
            kind = "tg" if r["tg_C"] else "peak"
            y0, y1, top, low = float(r["ylim0"]), float(r["ylim1"]), float(r["box_tl_y"]), float(r["box_bl_y"])
            assert float(r[f"{kind}_y"]) == pytest.approx(low - (float(r["event_y"]) - y0) / (y1 - y0) * (low - top))
            assert r[f"{kind}_inside_box"] == "True"
        assert check_scene(s) > 0  # tops on the drawn ink


def test_one_curve_has_no_strips():
    for seed in range(4):
        s = make_plot(cfg_with(curves=(1, 1)), seed)
        assert s.output == make_plot(load(), seed).output and s.runs[KEY].values == {}


def test_every_curve_takes_a_strip_also_one_on_a_right_scale():
    cfg = load().only([KEY, "right-scale", "curve-count"]).set("curve-count", count=[2, 4])
    for seed in range(6):
        s = make_plot(cfg, seed)
        assert "right" not in s.geometry["axes"] and s.runs["right-scale"].values["drawn"] == [True]
        assert all(line.axes.startswith("strip ") for line in s.spec.lines)
        right = s.runs["right-scale"].values
        assert right["strip_axes"][0] == [s.curves[i].axes_name for i in right["curves"][0]]


@pytest.mark.parametrize("scales", ["one scale", "own scales"])
@pytest.mark.parametrize("seed", [5, 15])
def test_right_limits_are_local_to_each_strip_and_use_the_whole_curve(scales, seed):
    keys = ["right-scale", "event-number", "axis-line-place"]
    cfg = cfg_with([scales], (2, 2), extra=keys).set("event-number", count=2)
    cfg = cfg.set("axis-line-place", place="through zero")
    for extra in ([], ["y-sign", "second-quantity", "return-loop"]):
        trial = cfg
        for key in extra:
            trial = trial.set(key, on=True, p=1)
        s = make_plot(trial, seed)
        right = s.runs["right-scale"].values
        assert right["drawn"] == [True]
        share, place = right["share"][0], right["place"][0]
        assert share == pytest.approx({5: 0.78579124, 15: 0.63107873}[seed])
        ys = s.runs[KEY].values["y_limits"][0]
        run = s.runs["axis-line-place"].values
        assert run["at_zero"] == [False] and "bottom" in run["reason"][0]
        assert set(run["strip_zeros"][0]) == {k for k, v in ys.items() if min(v) < 0 < max(v)}
        for c in s.curves:
            ax = c.handle.axes
            assert all(line.handle.axes is ax for line in c.lines)
            numbers = [tick for tick in ax.yaxis.get_major_ticks() if tick.get_loc() in ax.get_yticks()]
            assert numbers
            chosen = c.index in right["curves"][0]
            assert all(t.label2.get_visible() == chosen and t.label1.get_visible() != chosen for t in numbers)
            if not chosen:
                continue
            g = s.geometry["axes"][c.axes_name]
            a, b = g["ylim"]
            assert ys[c.axes_name] == [a, b]
            assert (b < a) == bool(extra)
            y = np.concatenate([line.y for line in c.lines])
            fraction = (y - a) / (b - a)
            assert np.nanmin(fraction) == pytest.approx(place * (1 - share))
            span = np.nanmax(fraction) - np.nanmin(fraction)
            assert span == pytest.approx(share)
            assert span * g["pos"][3] / s.geometry["pos"][3] == pytest.approx(share / 2)
            rows = [r for r in label_rows(s) if int(r["curve"]) == c.index]
            assert rows and {int(r["branch"]) for r in rows} == set(range(len(c.lines)))
            for r in rows:
                assert r["axis"] == c.axes_name
                assert (float(r["ylim0"]), float(r["ylim1"])) == pytest.approx((a, b))
                kind = "tg" if r["tg_C"] else "peak"
                top, bottom = float(r["box_tl_y"]), float(r["box_bl_y"])
                want = bottom - (float(r["event_y"]) - a) / (b - a) * (bottom - top)
                assert float(r[kind + "_y"]) == pytest.approx(want, abs=1e-6)


@pytest.mark.parametrize("scales", ["one scale", "own scales"])
def test_spacing_is_applied_before_strips_and_its_screen_distance_is_superseded(scales):
    cfg = cfg_with([scales], (2, 2), extra=["curve-spacing", "event-number"]).set("event-number", count=2)
    for seed in (5, 15):
        s = make_plot(cfg, seed)
        prior = make_plot(cfg.set(KEY, on=False), seed)
        spacing = s.runs["curve-spacing"].values
        assert spacing["screen_spacing_overridden"] and spacing["range"] == prior.runs["curve-spacing"].values["range"]
        for c, placed in zip(s.curves, prior.curves):
            assert c.shift == placed.shift and c.info["curve-spacing"] == placed.info["curve-spacing"]
            change = c.info[KEY]["offset"][0] if scales == "one scale" else 0
            assert np.allclose(c.y, placed.y + change)
        if scales == "one scale":
            lim = strips_of(s)
            assert lim[0]["ylim"][1] == pytest.approx(lim[1]["ylim"][0])


def test_a_matplotlib_without_the_label_groups_fails_loudly():
    import matplotlib.pyplot as plt
    from types import SimpleNamespace
    from dscgen.mutators.strips import label_groups
    with pytest.raises(RuntimeError, match=r"Figure\._align_label_groups\['y'\] is missing"):
        label_groups(SimpleNamespace())
    fig = plt.figure()
    try:
        assert hasattr(label_groups(fig), "join")  # the installed matplotlib has it
    finally:
        plt.close(fig)


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        load().set(KEY, scales=["log scale"])
    with pytest.raises(ConfigError, match="non-empty list"):
        load().set(KEY, scales=[])
