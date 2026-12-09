"""Item 95, curve-dash."""
import io

import pytest
from matplotlib.colors import to_rgb
from PIL import Image

from dscgen import ConfigError, load, make_plot
from dscgen.mutators.curve_dash import LINES

from .helpers import ink, with_test_mutators
from .test_points import ink_near


def points_on_ink(s, r=2, share=0.5):
    """Every peak and Tg point has ink within r pixels, at least `share` of the ink of its curve's color (pale, gray
    and thin lines have less ink than black ones). Returns how many points were checked. The same as in
    test_mut_curve_colors."""
    a = ink(Image.open(io.BytesIO(s.output)))
    n = 0
    for name, (x, y) in zip(s.points["names"], s.image.xy):
        if name[0] in ("peak", "tg"):
            want = share * (1 - min(to_rgb(s.curves[name[1]].color)))
            assert ink_near(a, x, y, r) >= want, (s.seed, name, x, y)
            n += 1
    return n


def cfg_with(curves=(1, 5), **values):
    cfg = load().only(["curve-count", "curve-dash"]).set("curve-count", count=list(curves))
    return cfg.set("curve-dash", **values) if values else cfg


def test_each_curve_is_drawn_with_its_own_pattern():
    seen, mixed = set(), 0
    for seed in range(16):
        s = make_plot(cfg_with(), seed)
        lines = s.runs["curve-dash"].values["line"]
        assert len(lines) == len(s.curves)  # one each, a lone curve too
        assert [c.handle.get_linestyle() for c in s.curves] == [LINES[v] for v in lines]
        seen.update(lines)
        mixed += len(set(lines)) > 1
    assert seen == set(LINES) and mixed > 3


def test_the_legend_shows_the_patterns():
    for seed in range(12):
        s = make_plot(cfg_with((3, 4)), seed)
        if not s.layout["legend"]:
            continue
        legend = s.curves[0].handle.axes.get_legend()
        assert [h.get_linestyle() for h in legend.get_lines()] == [c.handle.get_linestyle() for c in s.curves]


def test_a_branch_takes_its_curves_pattern():
    with with_test_mutators() as cfg:
        cfg = cfg.only(["test-branch", "curve-dash"]).set("curve-dash", line=["dotted", "dash-dot"])
        for seed in range(4):
            s = make_plot(cfg, seed)
            for c in s.curves:
                assert c.branches[0].handle.get_linestyle() == c.handle.get_linestyle() in (":", "-.")


def test_a_narrowed_list():
    s = make_plot(cfg_with((3, 3), line=["dashed"]), 1)
    assert {c.handle.get_linestyle() for c in s.curves} == {"--"}


def test_points_are_on_the_drawn_lines():
    # a point may fall in a gap: the gaps of the dotted line, 1.65 widths of 1.2 pt, are about 4 px at 150 dpi
    cfg = cfg_with((1, 3), line=["dotted", "dashed", "dash-dot"]).set("base", noise="low")
    assert sum(points_on_ink(make_plot(cfg, seed), r=3) for seed in range(8)) >= 10


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        cfg_with(line=["wavy"])
