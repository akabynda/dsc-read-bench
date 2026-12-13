"""Item 105, axis-color."""
import contextlib
import io

import numpy as np
import pytest
from matplotlib.colors import to_hex, to_rgb
from PIL import Image

from dscgen import MUTATORS, ConfigError, load, make_plot
from dscgen.mutator import Mutator

from .helpers import with_test_mutators

COLORS = {"black": "#000000", "dark gray": "#404040", "light gray": "#b0b0b0", "blue": "#1a3fc4"}
ALL = ("left", "right", "top", "bottom")


@contextlib.contextmanager
def probed(cfg):
    """cfg with a test mutator that notes, at draw_final after the others' hooks, the color of each spine and of the
    major and minor tick marks on each side of every axes."""
    def read(scene, fig, axes):
        spines, ticks = {}, {}
        for name, ax in axes.items():
            spines[name] = {s: to_hex(sp.get_edgecolor()) for s, sp in ax.spines.items()}
            found = {side: set() for side in ALL}
            for axis, sides in ((ax.xaxis, ("bottom", "top")), (ax.yaxis, ("left", "right"))):
                for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                    for line, side in zip((tick.tick1line, tick.tick2line), sides):
                        found[side].add(to_hex(line.get_markeredgecolor()))
            ticks[name] = found
        scene.info["spines"], scene.info["ticks"] = spines, ticks
    probe = Mutator(9140, "probe-axis-color", "draw", {}, lambda scene, m: scene.on("draw_final", read))
    MUTATORS[probe.key] = probe
    try:
        yield cfg.update({"mutators": {probe.key: {"on": True, "p": 1}}})
    finally:
        MUTATORS.pop(probe.key, None)


def cfg_with(color, part):
    return load().only(["axis-color"]).set("axis-color", color=[color], part=[part])


@pytest.mark.parametrize("color", list(COLORS))
@pytest.mark.parametrize("part", ["whole frame", "top and right only"])
def test_spines_and_tick_marks_have_the_color_on_the_chosen_sides(color, part):
    painted = ALL if part == "whole frame" else ("right", "top")
    with probed(cfg_with(color, part).set("base", style=["printout"])) as cfg:  # printout: marks on all four sides
        s = make_plot(cfg, 1)
        spines, ticks = s.info["spines"]["main"], s.info["ticks"]["main"]
        for side in ALL:
            want = COLORS[color] if side in painted else "#000000"
            assert spines[side] == want, (color, part, side)
            assert ticks[side] == {want}, (color, part, side)  # major and minor marks alike
        assert s.runs["axis-color"].values == {"color": [color], "part": [part]}


def colors_of_the_sides(s):
    """The color of each side of the axes box as drawn, from the ink across it: 255 - sum(255 - pixel) / width, the
    median along the side, with the line 0.8 pt = 1.667 px wide."""
    a = np.asarray(Image.open(io.BytesIO(s.output)).convert("RGB"), float)
    pts = dict(zip(s.points["names"], s.image.xy))
    tl, tr, bl = (pts[(c,)] for c in ("box_tl", "box_tr", "box_bl"))
    out = {}
    for side in ALL:
        if side in ("left", "right"):
            x, (y0, y1) = int(round((tl if side == "left" else tr)[0])), (int(tl[1]) + 6, int(bl[1]) - 6)
            profile = np.median(255 - a[y0:y1, x - 4:x + 5], axis=0)
        else:
            y, (x0, x1) = int(round((tl if side == "top" else bl)[1])), (int(tl[0]) + 6, int(tr[0]) - 6)
            profile = np.median(255 - a[y - 4:y + 5, x0:x1], axis=1)
        out[side] = 255 - profile.sum(axis=0) / (0.8 * 150 / 72)
    return out


@pytest.mark.parametrize("color", list(COLORS))
def test_the_drawn_color_of_each_side(color):
    for part, painted in (("whole frame", ALL), ("top and right only", ("right", "top"))):
        s = make_plot(cfg_with(color, part).set("base", noise="low", style=["plain"]), 0)
        for side, got in colors_of_the_sides(s).items():
            want = np.array(to_rgb(COLORS[color] if side in painted else "#000000")) * 255
            assert np.abs(got - want).max() < 4, (color, part, side, got)


def test_black_over_the_whole_frame_is_the_base_plot():
    for seed in range(4):
        assert make_plot(cfg_with("black", "whole frame"), seed).output == make_plot(load(), seed).output


def test_every_axes_of_the_figure_is_covered():
    with with_test_mutators() as cfg:
        for extra in ("test-right-axis", "test-inset"):
            with probed(cfg.only([extra, "test-curves", "axis-color"]).set("axis-color", color=["blue"],
                                                                           part=["whole frame"])) as c:
                s = make_plot(c, 1)
                assert len(s.info["spines"]) == 2
                for name, spines in s.info["spines"].items():
                    assert set(spines.values()) == {COLORS["blue"]}, (extra, name)


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        cfg_with("red", "whole frame")
    with pytest.raises(ConfigError, match="not among the options"):
        cfg_with("blue", "left and bottom")
