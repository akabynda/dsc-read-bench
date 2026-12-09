"""Item 96, curve-thickness."""
import io

import numpy as np
import pytest
from matplotlib.colors import to_rgb
from PIL import Image

from dscgen import ConfigError, load, make_plot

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
    cfg = load().only(["curve-count", "curve-thickness"]).set("curve-count", count=list(curves))
    return cfg.set("curve-thickness", **values) if values else cfg


def test_widths_one_for_all_or_per_curve():
    seen = set()
    for seed in range(16):
        s = make_plot(cfg_with(width=[0.4, 3]), seed)
        v = s.runs["curve-thickness"].values
        widths = [c.handle.get_linewidth() for c in s.curves]
        assert all(0.4 <= w <= 3 for w in widths)
        if v["scope"] == ["one for all"]:
            assert v["width"] == [widths[0]] and len(set(widths)) == 1
        else:
            assert v["width"] == widths and (len(widths) == 1 or len(set(widths)) == len(widths))
        seen.add(v["scope"][0])
    assert seen == {"one for all", "per curve"}


def drawn_width_px(s):
    """The ink of a black line summed down each column of the box, its median over the left fifth of the curve
    (before the base event, which sits at least 5 K in): the line's thickness in pixels on a near-flat stretch."""
    a = ink(Image.open(io.BytesIO(s.output)))
    pts = dict(zip(s.points["names"], s.image.xy))
    (x0, y0), (x1, y1) = pts[("box_tl",)], pts[("box_br",)]
    c = s.curves[0]
    xl = x0 + (x1 - x0) * (c.x[0] - s.geometry["xlim"][0]) / (s.geometry["xlim"][1] - s.geometry["xlim"][0])
    cols = np.arange(int(xl) + 3, int(xl + (x1 - x0) * 0.15))
    return float(np.median(a[int(y0) + 15:int(y1) - 15, cols].sum(axis=0)))


def test_the_drawn_line_is_as_thick_as_drawn():
    # a black line without noise (item 23 at 0), whose ink down a column is its thickness
    cfg = load().only(["curve-thickness", "noise-level"]).set("noise-level", sigma=[0, 0])
    cfg = cfg.set("base", style="printout", baseline="flat", event="melting")
    for seed in (1, 2):
        for width in (0.4, 1.5, 3.0):
            s = make_plot(cfg.set("curve-thickness", width=[width, width]), seed)
            assert drawn_width_px(s) == pytest.approx(width * 150 / 72, rel=0.02), width  # points at 150 dpi


def test_a_branch_takes_its_curves_width():
    with with_test_mutators() as cfg:
        cfg = cfg.only(["test-branch", "test-curves", "curve-thickness"]).set("curve-thickness", scope=["per curve"])
        for seed in range(4):
            s = make_plot(cfg, seed)
            for c in s.curves:
                assert c.branches[0].handle.get_linewidth() == c.handle.get_linewidth()


def test_points_are_on_thin_lines():
    cfg = cfg_with((1, 3), width=[0.4, 0.4]).set("base", noise="low")
    assert sum(points_on_ink(make_plot(cfg, seed)) for seed in range(8)) >= 10


def test_limits():
    for bad in ([0, 1], [-1, 1], [2, 1]):
        with pytest.raises(ConfigError):
            cfg_with(width=bad)
    with pytest.raises(ConfigError, match="not among the options"):
        cfg_with(scope=["per event"])
    cfg_with(width=[0.01, 0.01])
