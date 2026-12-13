"""Item 104, axis-thickness."""
import contextlib
import io

import numpy as np
import pytest
from PIL import Image

from dscgen import MUTATORS, ConfigError, load, make_plot
from dscgen.mutator import Mutator

from .helpers import ink, with_test_mutators


@contextlib.contextmanager
def probed(cfg):
    """cfg with a test mutator that notes, at draw_final after the others' hooks, the width of every spine of every
    axes, the width of the tick marks and of the first line."""
    def read(scene, fig, axes):
        scene.info["spines"] = {n: [sp.get_linewidth() for sp in ax.spines.values()] for n, ax in axes.items()}
        scene.info["ticks"] = axes["main"].xaxis.get_major_ticks()[0].tick1line.get_markeredgewidth()
        scene.info["line"] = axes["main"].lines[0].get_linewidth() if axes["main"].lines else None
    probe = Mutator(9139, "probe-axis-thickness", "draw", {}, lambda scene, m: scene.on("draw_final", read))
    MUTATORS[probe.key] = probe
    try:
        yield cfg.update({"mutators": {probe.key: {"on": True, "p": 1}}})
    finally:
        MUTATORS.pop(probe.key, None)


def cfg_with(width):
    return load().only(["axis-thickness"]).set("axis-thickness", width=width)


def test_the_spines_have_the_drawn_width_and_nothing_else_changes():
    with probed(cfg_with([0.4, 3.0])) as cfg:
        base_cfg = cfg.only(["probe-axis-thickness"])
        widths = set()
        for seed in range(8):
            s, base = make_plot(cfg, seed), make_plot(base_cfg, seed)
            (w,) = s.runs["axis-thickness"].values["width"]
            assert 0.4 <= w <= 3.0
            widths.add(round(w, 3))
            assert s.info["spines"] == {"main": [w] * 4}
            assert base.info["spines"] == {"main": [0.8] * 4}  # the base's width
            assert (s.info["ticks"], s.info["line"]) == (base.info["ticks"], base.info["line"])
        assert len(widths) == 8


def spine_width_px(s, side):
    """Ink summed across a spine, median along it: its width in pixels (a black line on white)."""
    a = ink(Image.open(io.BytesIO(s.output)))
    pts = dict(zip(s.points["names"], s.image.xy))
    tl, tr, bl = (pts[(c,)] for c in ("box_tl", "box_tr", "box_bl"))
    if side == "left":
        x, (y0, y1) = int(round(tl[0])), (int(tl[1]) + 6, int(bl[1]) - 6)
        return float(np.median(a[y0:y1, x - 8:x + 9].sum(axis=1)))
    y, (x0, x1) = int(round(bl[1])), (int(tl[0]) + 6, int(tr[0]) - 6)
    return float(np.median(a[y - 8:y + 9, x0:x1].sum(axis=0)))


@pytest.mark.parametrize("width", [0.4, 0.8, 2.0, 3.0])
def test_the_drawn_lines_are_as_wide_in_pixels(width):
    for seed, style in ((0, "plain"), (1, "printout")):
        s = make_plot(cfg_with([width, width]).set("base", noise="low", style=[style]), seed)
        for side in ("left", "bottom"):
            assert spine_width_px(s, side) == pytest.approx(width * 150 / 72, abs=0.06), (seed, side)


def test_every_axes_of_the_figure_is_covered():
    with with_test_mutators() as cfg:
        for extra in ("test-right-axis", "test-inset"):
            with probed(cfg.only([extra, "test-curves", "axis-thickness"]).set("axis-thickness", width=[2.5, 2.5])) as c:
                s = make_plot(c, 1)
                assert len(s.info["spines"]) == 2
                assert all(w == [2.5] * 4 for w in s.info["spines"].values()), extra


def test_limits():
    with pytest.raises(ConfigError, match="below the limit"):
        cfg_with([0, 1])
    with pytest.raises(ConfigError, match="below the limit"):
        cfg_with([-1, 1])
    with pytest.raises(ConfigError, match="A = 2 > B = 1"):
        cfg_with([2, 1])
    assert cfg_with(0.01).get("axis-thickness")["params"]["width"]["value"] == [0.01, 0.01]
