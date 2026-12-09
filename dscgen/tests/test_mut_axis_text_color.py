"""Item 66, axis-text-color."""
import contextlib

import numpy as np
import pytest
from matplotlib.colors import to_hex

from dscgen import MUTATORS, ConfigError, load, make_plot
from dscgen.mutator import Mutator

from .helpers import with_test_mutators
from .test_points import check_scene

KEY = "axis-text-color"
BLACK = "#000000"


def keep(scene, m):
    """After the colors: each axes' label (color, shown), its numbers' colors, and the lines drawn on it."""
    def read(scene, fig, axes):
        out = {}
        for name, ax in axes.items():
            numbers = {to_hex(t.get_color()) for t in ax.get_yticklabels() if t.get_text() and t.get_visible()}
            lines = {}
            for line, handle in zip(scene.spec.lines, scene.line_handles):
                if line.axes == name:
                    lines.setdefault(line.curve, to_hex(handle.get_color()))
            label = ax.yaxis.label
            out[name] = {"label": to_hex(label.get_color()), "label_shown": bool(label.get_text()),
                         "numbers": numbers, "offset": to_hex(ax.yaxis.get_offset_text().get_color()),
                         "lines": lines}
        scene.info["axes"] = out
    scene.on("draw_final", read)


def no_label(scene, m):
    scene.spec.ylabel.override = ""


PROBES = [Mutator(9661, "t66-keep", "draw", {}, keep), Mutator(9662, "t66-no-label", "layout", {}, no_label)]


@contextlib.contextmanager
def probe(cfg):
    for m in PROBES:
        MUTATORS[m.key] = m
    try:
        yield cfg.update({"mutators": {m.key: {"on": False, "p": 1} for m in PROBES}})
    finally:
        for m in PROBES:
            MUTATORS.pop(m.key, None)


def check_colors(s):
    """Each colored axes: what it shows of `what` in the color of a curve drawn on it (with strips, the frame's label
    in that of a strip's curve; with no curve, of a line on it), the rest black; nothing hidden or empty colored.
    Returns the choices seen."""
    v = s.runs[KEY].values
    info = s.info["axes"]
    on_strips = {k: c for name, a in info.items() if name.startswith("strip ") for k, c in a["lines"].items()}
    for name, what, curve, color, colored in zip(v["axes"], v["what"], v["curve"], v["color"], v["colored"]):
        a = info[name]
        shown = {"label": a["label_shown"], "numbers": bool(a["numbers"])}
        assert colored == [part for part in ("label", "numbers") if part in what and shown[part]]
        mine = {k: c for k, c in a["lines"].items() if k is not None}
        if mine:
            assert curve in mine and color == mine[curve] == s.curves[curve].color  # a curve drawn on this axes
        elif name == "main" and on_strips:
            assert curve in on_strips and color == on_strips[curve]  # the frame round the strips: a strip's curve
        else:
            assert curve is None and color in a["lines"].values()  # no curve on it: one of its lines
        assert a["label"] == (color if "label" in colored else BLACK)
        assert a["numbers"] <= ({color} if "numbers" in colored else {BLACK})
        assert a["offset"] == (color if "numbers" in colored else BLACK)
    shows = {name for name, a in info.items() if a["label_shown"] or a["numbers"]}
    with_lines = {name for name, a in info.items() if a["lines"]} | ({"main"} if on_strips else set())
    assert set(v["axes"]) == shows & with_lines  # every axes that shows texts and has curves or lines to take
    return set(v["what"])


def test_one_curve():
    with probe(load()) as cfg:
        cfg = cfg.only([KEY, "t66-keep"]).set("base", style=["plain"])
        seen = set()
        for seed in range(12):
            s = make_plot(cfg, seed)
            assert s.runs[KEY].values["axes"] == ["main"] and s.runs[KEY].values["curve"] == [0]
            seen.update(check_colors(s))
            assert s.runs[KEY].values["color"] == [s.curves[0].color] != [BLACK]
        assert seen == {"label", "numbers", "label and numbers"}


def test_several_curves_and_a_right_scale():
    with probe(load()) as cfg:
        cfg = cfg.only([KEY, "t66-keep", "curve-count", "right-scale"]).set("curve-count", count=[2, 5])
        right = 0
        for seed in range(10):
            s = make_plot(cfg, seed)
            check_colors(s)
            right += "right" in s.runs[KEY].values["axes"]
        assert right == 10  # the right scale's texts take a color of a curve drawn on it


def test_strips_color_the_one_label_like_a_strips_curve():
    with probe(load()) as cfg:
        cfg = cfg.only([KEY, "t66-keep", "curve-count", "strips"]).set("curve-count", count=[2, 4])
        cfg = cfg.set("base", style=["plain", "report"])  # curves in colors
        labels = 0
        for seed in range(12):
            s = make_plot(cfg, seed)
            check_colors(s)
            v = s.runs[KEY].values
            assert v["axes"][0] == "main" and set(v["axes"][1:]) <= {f"strip {b}" for b in range(len(s.curves))}
            labels += "label" in v["colored"][0]
            assert all(c in ([], ["numbers"]) for c in v["colored"][1:])  # a strip shows numbers, no label
        assert labels >= 4


def test_an_empty_label_is_not_colored():
    with probe(load()) as cfg:
        cfg = cfg.only([KEY, "t66-keep", "t66-no-label"]).set(KEY, what=["label", "label and numbers"])
        for seed in range(6):
            s = make_plot(cfg, seed)
            check_colors(s)
            assert s.runs[KEY].values["colored"] in ([[]], [["numbers"]])


def test_an_axes_without_curves_takes_its_lines_color():
    with with_test_mutators() as cfg:
        with probe(cfg) as cfg:
            cfg = cfg.only([KEY, "t66-keep", "test-inset"])
            for seed in range(4):
                s = make_plot(cfg, seed)
                check_colors(s)
                v = s.runs[KEY].values
                assert v["axes"] == ["main", "inset"] and v["color"][1] == to_hex("gray")


def test_only_colors_change():
    for seed in range(6):
        base, s = make_plot(load(), seed), make_plot(load().only([KEY]), seed)
        assert s.geometry == base.geometry and np.array_equal(s.image.xy, base.image.xy)
        assert s.output != base.output or s.knobs["style"] == "printout"  # black curves leave the texts black
    low = load().only([KEY, "curve-count"]).set("curve-count", count=[1, 3]).set("base", noise="low")
    assert sum(check_scene(make_plot(low, seed)) for seed in range(4)) >= 4


def test_limits():
    load().set(KEY, what=["numbers"])
    with pytest.raises(ConfigError, match="not among the options"):
        load().set(KEY, what=["ticks"])
    with pytest.raises(ConfigError, match="non-empty list"):
        load().set(KEY, what=[])
