"""Item 143, grid-style."""
import contextlib
import io

import numpy as np
import pytest
from PIL import Image

from dscgen import MUTATORS, ConfigError, load, make_plot
from dscgen.mutator import Mutator

from .helpers import ink, with_test_mutators

DASH = {"solid": "-", "dashed": "--", "dotted": ":"}


@contextlib.contextmanager
def probed(cfg):
    """cfg with a test mutator that notes, at draw_final after the others' hooks, for every axes and each of its two
    axes the visibility, line style and opacity of the first grid line, and the tick positions of the main axes."""
    def read(scene, fig, axes):
        info = {}
        for name, ax in axes.items():
            info[name] = [(g.get_visible(), g.get_linestyle(), g.get_alpha())
                          for g in (ax.xaxis.get_gridlines()[0], ax.yaxis.get_gridlines()[0])]
        scene.info["grid"] = info
        scene.info["ticks"] = (list(axes["main"].get_xticks()), list(axes["main"].get_xlim()))
    probe = Mutator(9143, "probe-143", "draw", {}, lambda scene, m: scene.on("draw_final", read))
    MUTATORS[probe.key] = probe
    try:
        yield cfg.update({"mutators": {probe.key: {"on": True, "p": 1}}})
    finally:
        MUTATORS.pop(probe.key, None)


def cfg_with(line, density=(0.15, 0.9)):
    return load().only(["grid-style"]).set("grid-style", line=[line], density=list(density))


@pytest.mark.parametrize("line", list(DASH))
def test_the_grid_lines_have_the_dash_and_a_density_from_the_interval(line):
    with probed(cfg_with(line).set("base", style=["plain", "report"])) as cfg:  # the looks that have a grid
        seen = set()
        for seed in range(4):
            s = make_plot(cfg, seed)
            (density,) = s.runs["grid-style"].values["density"]
            assert 0.15 <= density <= 0.9 and s.runs["grid-style"].values["line"] == [line]
            seen.add(density)
            for visible, dash, alpha in s.info["grid"]["main"]:
                assert visible and dash == DASH[line] and alpha == density
        assert len(seen) == 4


def test_a_plot_with_no_grid_keeps_none():
    with probed(cfg_with("dotted").set("base", style=["printout"])) as cfg:  # the printout look has no grid
        s = make_plot(cfg, 0)
        assert all(not visible for visible, _, _ in s.info["grid"]["main"])
        assert s.output == make_plot(cfg.only(["probe-143"]), 0).output


def test_only_the_lines_that_exist_are_styled():
    """After grid-lines (item 142) keeps vertical lines only, the horizontal ones stay absent."""
    cfg = load().only(["grid-lines", "grid-style"]).set("grid-lines", lines=["vertical"])
    cfg = cfg.set("grid-style", line=["dashed"], density=[0.7, 0.7]).set("base", style=["plain"])
    with probed(cfg) as c:
        s = make_plot(c, 0)
        (x, y) = s.info["grid"]["main"]
        assert x == (True, "--", 0.7) and not y[0]


def mean_grid_ink(s):
    """Mean ink down the first inner vertical grid line, rows where the curve crosses it left out."""
    a = ink(Image.open(io.BytesIO(s.output)))
    pts = dict(zip(s.points["names"], s.image.xy))
    (left, top), (right, _), (_, bottom) = pts[("box_tl",)], pts[("box_tr",)], pts[("box_bl",)]
    xs, (x0, x1) = s.info["ticks"]
    t = next(t for t in xs if x0 + 0.1 * (x1 - x0) < t < x1 - 0.1 * (x1 - x0))
    column = a[int(top) + 4:int(bottom) - 4, int(round(left + (t - x0) / (x1 - x0) * (right - left)))]
    return float(column[column < 0.4].mean())


def test_the_ink_follows_the_dash_and_the_density():
    ink_of = {}
    for line in DASH:
        for density in (0.2, 0.8):
            with probed(cfg_with(line, (density, density)).set("base", noise="low", style=["plain"])) as cfg:
                ink_of[line, density] = mean_grid_ink(make_plot(cfg, 0))
    for density in (0.2, 0.8):
        assert ink_of["solid", density] > ink_of["dashed", density] > ink_of["dotted", density]
        assert ink_of["dotted", density] < 0.6 * ink_of["solid", density]
    for line in DASH:  # opacity: four times the density gives about four times the ink
        assert ink_of[line, 0.8] / ink_of[line, 0.2] == pytest.approx(4, rel=0.3)


def test_every_axes_of_the_figure_is_covered():
    with with_test_mutators() as cfg:
        for extra in ("test-right-axis", "test-inset"):
            with probed(cfg.only([extra, "test-curves", "grid-lines", "grid-style"]).set(
                    "grid-lines", lines=["horizontal"]).set("grid-style", line=["dotted"], density=[0.5, 0.5])) as c:
                s = make_plot(c, 1)
                assert len(s.info["grid"]) == 2
                for name, (x, y) in s.info["grid"].items():
                    assert y == (True, ":", 0.5) and not x[0], (extra, name)


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        cfg_with("dash-dot")
    with pytest.raises(ConfigError, match="below the limit"):
        cfg_with("solid", (0, 0.5))
    with pytest.raises(ConfigError, match="above the limit"):
        cfg_with("solid", (0.5, 1.5))
    assert cfg_with("solid", (1, 1)).get("grid-style")["params"]["density"]["value"] == [1, 1]
