"""Item 34, second-quantity."""
import contextlib

import numpy as np
import pytest
from matplotlib.colors import to_hex

from dscgen import MUTATORS, ConfigError, load, make_plot
from dscgen.labels import columns, rows
from dscgen.mutator import Mutator
from dscgen.params import Choice

from .helpers import with_test_mutators
from .test_points import check_scene

KEY = "second-quantity"
KEPT = ("seed", "curve", "branch", "event_number", "n_events", "event", "direction", "onset_C", "peak_C", "dH", "tg_C",
        "event_y", "mass_mg", "color", "label", "noise_sigma", "axis", "panel", "xlim0", "xlim1", "ylim0", "ylim1",
        "onset_covered", "peak_covered", "tg_covered")


def cfg_with(more=(), **values):
    values = {"count": [1, 3], "loss": [5, 40], "width": [0.05, 0.25], **values}
    return load().only([KEY, *more]).set(KEY, **values)


def mass_line(s):
    (line,) = [line for line in s.spec.lines if line.axes == "mass"]
    return line


def _axes(scene, m):
    """After the final layout, in scene.info: the mass axes' label, tick side and its tick numbers' box; the right
    axes' (test-right-axis) box with its numbers; whether the main axes draw ticks on the right; display pixels."""
    def grab(scene, fig, axes):
        renderer = fig.canvas.get_renderer()
        ax = axes["mass"]
        scene.info["label"] = ax.get_ylabel()
        scene.info["side"] = ax.yaxis.get_ticks_position()
        scene.info["mass_numbers"] = ax.yaxis.get_tightbbox(renderer).extents.tolist()
        scene.info["main_right_ticks"] = any(t.tick2line.get_visible() for t in axes["main"].yaxis.get_major_ticks())
        if "right" in axes:
            scene.info["right_numbers"] = axes["right"].yaxis.get_tightbbox(renderer).extents.tolist()
    scene.on("draw_final", grab)


LOCAL = [Mutator(9311, "test-mass-axes", "draw", {}, _axes),
         Mutator(64, "curve-dash", "layout", {"line": Choice(("solid", "dashed", "dotted", "dash-dot"))},
                 lambda scene, m: None, _stream_id=MUTATORS["curve-dash"]._stream_id)]  # stand-in for item 64


@contextlib.contextmanager
def local(cfg, on=("test-mass-axes",), **settings):
    saved = {m.key: MUTATORS.get(m.key) for m in LOCAL}
    for m in LOCAL:
        MUTATORS[m.key] = m
    try:
        defaults = {"curve-dash": {"line": ["solid", "dashed", "dotted", "dash-dot"]}}
        yield cfg.update({"mutators": {m.key: {"on": m.key in on, "p": 1, **defaults.get(m.key, {}),
                                               **settings.get(m.key, {})} for m in LOCAL}})
    finally:
        for key, m in saved.items():
            if m is None:
                MUTATORS.pop(key, None)
            else:
                MUTATORS[key] = m


def test_no_rows_and_the_curves_rows_unchanged():
    cols = columns(MUTATORS)
    more = ["event-number", "curve-count"]
    for seed in range(8):
        s = make_plot(cfg_with(more).set("event-number", count=[1, 3]).set("curve-count", count=[1, 3]), seed)
        b = make_plot(load().only(more).set("event-number", count=[1, 3]).set("curve-count", count=[1, 3]), seed)
        got, want = rows(s, "x.png", cols), rows(b, "x.png", cols)
        assert [{k: r[k] for k in KEPT} for r in got] == [{k: r[k] for k in KEPT} for r in want]
        assert all(r["axis"] == "main" for r in got) and "mass" in s.geometry["axes"]


def test_mass_starts_at_100_and_falls_in_steps():
    for seed in range(12):
        s = make_plot(cfg_with(), seed)
        v = s.runs[KEY].values
        n = v["count"][0]
        assert 1 <= n <= 3 and len(v["place_C"]) == len(v["loss"]) == len(v["width"]) == n
        line, (c,) = mass_line(s), s.curves
        assert np.allclose(line.x, c.x, rtol=0, atol=1e-9) and line.y[0] == pytest.approx(100, abs=1e-12)
        assert np.all(np.diff(line.y) <= 1e-12)  # falls from left to right
        left = 100 * np.prod([1 - loss / 100 for loss in v["loss"]])
        assert line.y[-1] >= left - 1e-9  # no more than the losses take
        assert line.kw["ls"] == "-" and "label" not in line.kw


def test_steps_lie_apart_with_level_stretches_between():
    reach = np.arctanh(0.96) / 2  # a step is within 2 % of its levels beyond its middle ± 0.973 spans
    for seed in range(20):
        s = make_plot(cfg_with(count=[2, 4], loss=[10, 40], width=[0.05, 0.2]), seed)
        v, w = s.runs[KEY].values, s.window
        spans = [x * w.width for x in v["width"]]
        ends = [(c - reach * d, c + reach * d) for c, d in zip(v["place_C"], spans)]
        assert ends[0][0] >= w.start - 1e-9 and ends[-1][1] <= w.start + w.width + 1e-9  # whole inside the window
        assert all(b0 < a1 for (_, b0), (a1, _) in zip(ends, ends[1:]))  # apart, in order
        line = mass_line(s)
        T = np.linspace(w.start, w.start + w.width, 100001)
        M = np.interp(s.units.x(T), line.x, line.y)
        left, losses = 100.0, [0.0] + list(v["loss"]) + [0.0]
        for k, (a, b) in enumerate(ends):  # level, within 2 % of the steps on either side, from one step to the next
            near = 0.03 * (losses[k] + losses[k + 1] + losses[k + 2]) / 100
            assert M[np.argmin(np.abs(T - a))] == pytest.approx(left, rel=near)
            left *= 1 - losses[k + 1] / 100
            assert M[np.argmin(np.abs(T - b))] == pytest.approx(left, rel=near)


@pytest.mark.parametrize("seed, keys", [(0, ["curve-left-end"]), (5, ["curve-left-end"]), (15, ["curve-left-end"]),
                                       (142, ["record-step"]), (0, ["record-step", "curve-left-end"]),
                                       (142, ["record-step", "cooling"])])
def test_mass_covers_the_window_without_changing_dsc(seed, keys):
    cfg = load().set("cooling", direction="cooling")
    base = make_plot(cfg.only(keys), seed)
    full = make_plot(cfg.only([KEY]), seed)
    s = make_plot(cfg.only([KEY, *keys]), seed)
    m, c = mass_line(s), s.curves[0]
    assert m.y[0] == 100
    assert s.runs[KEY].values == full.runs[KEY].values
    for center in s.runs[KEY].values["place_C"]:
        assert m.x[0] < s.units.x(center) < m.x[-1]
    np.testing.assert_array_equal(m.x, mass_line(full).x)
    np.testing.assert_array_equal(m.y, mass_line(full).y)
    np.testing.assert_array_equal(c.y, base.curves[0].y)
    assert c.events[0].truth == base.curves[0].events[0].truth
    assert s.geometry["xlim"] == pytest.approx(base.geometry["xlim"], abs=1e-9)


def test_its_color_is_one_no_curve_uses():
    seen = set()
    cfg = cfg_with(["curve-count"]).set("curve-count", count=[1, 6])
    for seed in range(10):
        s = make_plot(cfg, seed)
        color = to_hex(mass_line(s).kw["color"])
        seen.add(color)
        curves = {c.color for c in s.curves}
        assert color not in curves or len(curves) >= 7
    assert len(seen) > 2


def test_with_every_palette_color_taken_a_dash_no_curve_has():
    cfg = cfg_with(["curve-count"]).set("curve-count", count=[7, 7])
    shared = 0
    for seed in range(12):
        s = make_plot(cfg, seed)
        line = mass_line(s)
        if s.layout["colors"] != "distinct":
            assert line.kw["ls"] == "-" and to_hex(line.kw["color"]) not in {c.color for c in s.curves}
            continue
        shared += 1  # seven distinct curves take the whole palette
        assert to_hex(line.kw["color"]) in {c.color for c in s.curves}
        assert line.kw["ls"] in ("--", ":", "-.") and s.runs[KEY].values["line"] == [
            {"--": "dashed", ":": "dotted", "-.": "dash-dot"}[line.kw["ls"]]]
    assert shared


def test_one_step_has_its_place_loss_and_width():
    checked = 0
    for seed in range(20):
        s = make_plot(cfg_with(count=[1, 1], loss=[10, 60], width=[0.03, 0.08]), seed)
        v = s.runs[KEY].values
        (place,), (loss,), (width,) = v["place_C"], v["loss"], v["width"]
        span = width * s.window.width
        T, y = s.curves[0].T, mass_line(s).y
        if not (T[0] + 3 * span < place < T[-1] - 3 * span):
            continue  # the step and its tails inside the window
        checked += 1
        assert y[-1] == pytest.approx(100 - loss, rel=1e-3)
        half = T[np.argmin(np.abs(y - (100 - loss / 2)))]
        assert half == pytest.approx(place, abs=0.1)
        slope = np.gradient(y, T)[np.argmin(np.abs(T - place))]
        assert slope == pytest.approx(-loss / span, rel=0.01)  # the tangent spans `width` of the window
    assert checked >= 8


def test_its_own_scale_on_the_right():
    with local(cfg_with()) as cfg:
        for seed in range(4):
            s = make_plot(cfg, seed)
            assert s.info["label"] == "Mass (%)" and s.info["side"] == "right" and not s.info["main_right_ticks"]
            assert s.geometry["axes"]["mass"]["pos"] == s.geometry["axes"]["main"]["pos"]


def test_beyond_a_right_scale_put_before_it():
    with with_test_mutators() as base, local(base.only(["test-curves", "test-right-axis", KEY])
                                            .set("test-curves", k=[2, 2])) as cfg:
        for seed in range(4):
            s = make_plot(cfg, seed)
            (offset,) = s.runs[KEY].values["offset_pt"]
            assert offset > 0
            right, mine = s.info["right_numbers"], s.info["mass_numbers"]
            assert mine[0] >= right[2]  # the mass numbers start past the right scale's numbers and label
            assert s.layout and len(rows(s, "x.png", columns(MUTATORS))) == 2


def test_the_dash_is_chosen_as_the_curves():
    with local(cfg_with(), on=("curve-dash",), **{"curve-dash": {"line": ["dotted"]}}) as cfg:
        s = make_plot(cfg, 3)
        assert mass_line(s).kw["ls"] == ":" and s.runs[KEY].values["line"] == ["dotted"]
    with local(cfg_with(), on=("curve-dash",), **{"curve-dash": {"line": ["solid", "dashed", "dotted", "dash-dot"]}}) \
            as cfg:
        assert len({mass_line(make_plot(cfg, seed)).kw["ls"] for seed in range(16)}) == 4


def test_points_on_the_drawn_lines():
    cfg = cfg_with(["event-number"]).set("event-number", count=[1, 3]).set("base", noise="low")
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(6)) >= 6


def test_limits():
    for name, bad in (("count", 0), ("count", [1.5, 2]), ("loss", 0), ("loss", [10, 100]), ("width", [0, 0.1]),
                      ("width", [0.5, 1])):
        with pytest.raises(ConfigError):
            cfg_with(**{name: bad})
    cfg_with(count=[1, 10], loss=[0.1, 99.9], width=[0.001, 0.999])
    with pytest.raises(ConfigError, match="cannot lie apart"):  # the fewest and narrowest steps do not fit
        cfg_with(count=[3, 4], width=[0.2, 0.3])
    cfg_with(count=[2, 4], width=[0.25, 0.3])  # the fewest and narrowest fit; wider draws are drawn again


def test_other_draws_stay():
    with with_test_mutators() as cfg:
        for seed in range(5):
            a = make_plot(cfg.only(["test-float"]), seed)
            b = make_plot(cfg.only(["test-float", KEY]), seed)
            assert a.runs["test-float"].values == b.runs["test-float"].values
            assert np.array_equal(a.curves[0].noisy, b.curves[0].noisy) and a.knobs == b.knobs
