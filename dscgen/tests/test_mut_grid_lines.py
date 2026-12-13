"""Item 107, grid-lines."""
import contextlib
import io

import numpy as np
import pytest
from PIL import Image

from dscgen import MUTATORS, ConfigError, load, make_plot
from dscgen.mutator import Mutator

from .helpers import ink, with_test_mutators

WANT = {"none": (False, False), "vertical": (True, False), "horizontal": (False, True), "both": (True, True)}


@contextlib.contextmanager
def probed(cfg):
    """cfg with a test mutator that notes, at draw_final after the others' hooks, for every axes whether its x axis
    (vertical lines) and its y axis (horizontal lines) have visible grid lines, and the tick positions of the main
    axes."""
    def read(scene, fig, axes):
        scene.info["grid"] = {n: (any(g.get_visible() for g in ax.xaxis.get_gridlines()),
                                  any(g.get_visible() for g in ax.yaxis.get_gridlines())) for n, ax in axes.items()}
        scene.info["ticks"] = (list(axes["main"].get_xticks()), list(axes["main"].get_yticks()))
        scene.info["lim"] = (axes["main"].get_xlim(), axes["main"].get_ylim())
        scene.info["style"] = {n: [(g.get_linestyle(), g.get_alpha()) for g in (ax.xaxis.get_gridlines()[0],
                                                                                 ax.yaxis.get_gridlines()[0])]
                               for n, ax in axes.items()}
    probe = Mutator(9142, "probe-grid-lines", "draw", {}, lambda scene, m: scene.on("draw_final", read))
    MUTATORS[probe.key] = probe
    try:
        yield cfg.update({"mutators": {probe.key: {"on": True, "p": 1}}})
    finally:
        MUTATORS.pop(probe.key, None)


def cfg_with(lines):
    return load().only(["grid-lines"]).set("grid-lines", lines=[lines])


@pytest.mark.parametrize("option", list(WANT))
def test_the_grid_lines_drawn_are_those_of_the_choice(option):
    with probed(cfg_with(option)) as cfg:
        base_cfg = cfg.only(["probe-grid-lines"])
        for seed in range(6):  # the three looks: grid on both axes, with a dash, or none
            s = make_plot(cfg, seed)
            assert s.info["grid"] == {"main": WANT[option]}, (option, seed)
            assert s.runs["grid-lines"].values["lines"] == [option]
            assert make_plot(base_cfg, seed).info["grid"]["main"] in ((True, True), (False, False))  # as the look


def test_a_look_without_a_grid_gets_the_default_line_and_one_with_keeps_its_own():
    with probed(cfg_with("both").set("base", style=["printout"])) as cfg:  # printout has no grid
        s = make_plot(cfg, 0)
        assert s.info["grid"]["main"] == (True, True)
    with probed(cfg_with("vertical").set("base", style=["report"])) as cfg:  # report: dashed, alpha 0.5
        s = make_plot(cfg, 0)
        assert s.info["grid"]["main"] == (True, False)
    with probed(cfg_with("horizontal").set("base", style=["report"])) as cfg:  # the look's dash and opacity stay
        assert make_plot(cfg, 0).info["style"]["main"][1] == ("--", 0.5)


def grid_ink(s, kind):
    """Median ink along the first vertical (or horizontal) grid line inside the axes box, from the tick positions and
    limits probed in the plot and the box corners in pixels."""
    a = ink(Image.open(io.BytesIO(s.output)))
    pts = dict(zip(s.points["names"], s.image.xy))
    (left, top), (right, _), (_, bottom) = pts[("box_tl",)], pts[("box_tr",)], pts[("box_bl",)]
    (x0, x1), (y0, y1) = s.info["lim"]
    xs, ys = s.info["ticks"]
    values = []
    if kind == "vertical":
        for t in xs:
            if x0 + 0.1 * (x1 - x0) < t < x1 - 0.1 * (x1 - x0):
                col = int(round(left + (t - x0) / (x1 - x0) * (right - left)))
                values.append(np.median(a[int(top) + 4:int(bottom) - 4, col]))
    else:
        for t in ys:
            if y0 + 0.1 * (y1 - y0) < t < y1 - 0.1 * (y1 - y0):
                row = int(round(bottom - (t - y0) / (y1 - y0) * (bottom - top)))
                values.append(np.median(a[row, int(left) + 4:int(right) - 4]))
    return max(values)


@pytest.mark.parametrize("option", list(WANT))
def test_the_ink_of_the_lines(option):
    with probed(cfg_with(option).set("base", noise="low", style=["plain"])) as cfg:
        s = make_plot(cfg, 0)
        for kind, drawn in zip(("vertical", "horizontal"), WANT[option]):
            value = grid_ink(s, kind)
            assert (0.03 < value < 0.2) if drawn else (value < 0.01), (option, kind, value)  # alpha 0.3 of the plain look


def test_an_inset_has_its_grid_in_the_looks_style_and_a_right_axis_none():
    with with_test_mutators() as cfg:
        for style, dash in (("report", "--"), ("plain", "-")):
            with probed(cfg.only(["test-inset", "test-curves", "grid-lines"]).set("grid-lines", lines=["horizontal"]).set(
                    "base", style=[style])) as c:
                s = make_plot(c, 1)
                assert s.info["grid"] == {"main": (False, True), "inset": (False, True)}
                assert s.info["style"]["inset"][1] == s.info["style"]["main"][1] == (dash, 0.5 if style == "report" else 0.3)
        with probed(cfg.only(["test-right-axis", "test-curves", "grid-lines"]).set("grid-lines", lines=["both"])) as c:
            grid = make_plot(c, 1).info["grid"]
            assert grid["main"] == (True, True) and grid["right"] == (False, False)  # shares the main box


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        cfg_with("diagonal")
    with pytest.raises(ConfigError, match="non-empty list"):
        load().set("grid-lines", lines=[])
