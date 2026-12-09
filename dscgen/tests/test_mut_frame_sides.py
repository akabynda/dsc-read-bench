"""Item 136, frame-sides."""
import contextlib
import io

import numpy as np
import pytest
from PIL import Image

from dscgen import MUTATORS, ConfigError, load, make_plot
from dscgen.mutator import Mutator

from .helpers import ink, with_test_mutators

KEEP = {"all four": {"left", "right", "top", "bottom"}, "left and bottom": {"left", "bottom"},
        "bottom only": {"bottom"}}


@contextlib.contextmanager
def probed(cfg):
    """cfg with a test mutator that, after the others' hooks at draw_final, notes for every axes which spines are
    drawn and which sides have tick marks."""
    def read(scene, fig, axes):
        out = {}
        for name, ax in axes.items():
            x, y = ax.xaxis.get_major_ticks()[0], ax.yaxis.get_major_ticks()[0]
            marks = {"bottom": x.tick1line.get_visible(), "top": x.tick2line.get_visible(),
                     "left": y.tick1line.get_visible(), "right": y.tick2line.get_visible()}
            out[name] = ({s for s, sp in ax.spines.items() if sp.get_visible()}, {s for s, v in marks.items() if v})
        scene.info["frame"] = out
    probe = Mutator(9136, "probe-136", "draw", {}, lambda scene, m: scene.on("draw_final", read))
    MUTATORS[probe.key] = probe
    try:
        yield cfg.update({"mutators": {probe.key: {"on": True, "p": 1}}})
    finally:
        MUTATORS.pop(probe.key)


def cfg_with(sides):
    return load().only(["frame-sides"]).set("frame-sides", sides=sides)


def test_the_drawn_spines_and_ticks_are_those_of_the_choice():
    for option, keep in KEEP.items():
        with probed(cfg_with([option])) as cfg:
            base_cfg = cfg.only(["probe-136"])
            for seed in range(6):  # the three looks, one of which has ticks on all four sides
                s, base = make_plot(cfg, seed), make_plot(base_cfg, seed)
                (spines, ticks), (base_spines, base_ticks) = s.info["frame"]["main"], base.info["frame"]["main"]
                assert base_spines == KEEP["all four"]
                assert spines == keep, (option, seed)
                assert ticks == base_ticks & keep, (option, seed)  # marks of the sides that stay are as they were
                assert s.runs["frame-sides"].values["sides"] == [option]


def test_all_four_sides_is_the_base_plot():
    for seed in range(6):
        assert make_plot(cfg_with(["all four"]), seed).output == make_plot(load(), seed).output


def edge_ink(s, side):
    """Median over the length of one side of the axes box of the ink within a pixel of it, in the saved image."""
    a = ink(Image.open(io.BytesIO(s.output)))
    pts = dict(zip(s.points["names"], s.image.xy))
    tl, tr, br, bl = (pts[(c,)] for c in ("box_tl", "box_tr", "box_br", "box_bl"))
    if side in ("left", "right"):
        x, (y0, y1) = int(round((tl if side == "left" else tr)[0])), (int(tl[1]) + 6, int(bl[1]) - 6)
        return float(np.median(a[y0:y1, x - 1:x + 2].max(axis=1)))
    y, (x0, x1) = int(round((tl if side == "top" else bl)[1])), (int(tl[0]) + 6, int(tr[0]) - 6)
    return float(np.median(a[y - 1:y + 2, x0:x1].max(axis=0)))


def test_the_ink_of_each_side_of_the_box():
    for option, keep in KEEP.items():
        for seed in (0, 1, 2):
            s = make_plot(cfg_with([option]).set("base", noise="low"), seed)
            for side in ("left", "right", "top", "bottom"):
                value = edge_ink(s, side)
                assert (value > 0.8) if side in keep else (value < 0.35), (option, seed, side, value)


def test_every_axes_of_the_figure_is_covered():
    """A right axis (twinx) and an inset keep only the chosen spines too."""
    with with_test_mutators() as cfg:
        for extra in ("test-right-axis", "test-inset"):
            with probed(cfg.only([extra, "test-curves", "frame-sides"]).set("frame-sides", sides=["left and bottom"])) as c:
                s = make_plot(c, 1)
                frame = s.info["frame"]
                assert len(frame) == 2
                for name, (spines, ticks) in frame.items():
                    assert not spines & {"top", "right"}, (extra, name)
                    assert not ticks & {"top", "right"}, (extra, name)
                assert any("left" in spines or "bottom" in spines for spines, _ in frame.values())


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        load().set("frame-sides", sides=["top only"])
    with pytest.raises(ConfigError, match="non-empty list"):
        load().set("frame-sides", sides=[])
