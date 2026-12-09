"""Item 97, markers."""
import io

import numpy as np
import pytest
from matplotlib.colors import to_hex, to_rgb
from PIL import Image

from dscgen import ConfigError, load, make_plot
from dscgen.mutators.markers import SHAPES, marker_indices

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


def cfg_with(curves=(1, 4), **values):
    cfg = load().only(["curve-count", "markers"]).set("curve-count", count=list(curves))
    return cfg.set("markers", **values) if values else cfg


def test_markers_as_drawn():
    seen = set()
    for seed in range(12):
        s = make_plot(cfg_with(count=[5, 20], size=[3, 8]), seed)
        v = s.runs["markers"].values
        (n,), (size,) = v["count"], v["size"]
        assert 5 <= n <= 20 and 3 <= size <= 8
        for c, shape, fill in zip(s.curves, v["shape"], v["fill"], strict=True):
            h = c.handle
            assert h.get_marker() == SHAPES[shape] and h.get_markersize() == size
            face = h.get_markerfacecolor()
            assert (face == "none") if fill == "hollow" else (to_hex(face) == c.color)
            every = h.get_markevery()
            assert len(every) == n and len(set(np.diff(every))) <= 1  # equally many points apart
            assert every[0] + every[-1] in (len(c.x) - 1, len(c.x) - 2)  # centered on the curve
            seen.add((shape, fill))
    assert len(seen) == 8


def test_the_legend_shows_the_markers():
    shown = 0
    for seed in range(10):
        s = make_plot(cfg_with((3, 4)), seed)
        legend = s.curves[0].handle.axes.get_legend()
        if legend is None:
            continue
        shown += 1
        assert [h.get_marker() for h in legend.get_lines()] == [c.handle.get_marker() for c in s.curves]
    assert shown


def test_marker_indices():
    assert marker_indices(1001, 13) == [2 + 83 * i for i in range(13)]
    assert marker_indices(1001, 1) == [500]
    assert marker_indices(1001, 2) == [0, 1000]
    assert marker_indices(5, 9) == [0, 1, 2, 3, 4]  # more markers than points: one on each


def test_markers_skip_breaks_of_the_line():
    with with_test_mutators() as cfg:
        cfg = cfg.only(["markers", "line-breaks", "test-curves", "test-branch"]).set("markers", count=[20, 20])
        cfg = cfg.set("line-breaks", number=[3, 4], length=[0.04, 0.06])
        for seed in range(4):
            s = make_plot(cfg, seed)
            for c in s.curves:
                for line in c.lines:
                    h = line.handle
                    x, y = h.get_xdata(), h.get_ydata()
                    every = h.get_markevery()
                    marked = line.x[marker_indices(len(line.x), 20)]
                    assert set(x[every]) <= set(marked) and np.all(np.isfinite(y[every]))
                    gaps = c.info["line-breaks"]["gaps_C"][0]
                    outside = [t for t in marked if not any(s.units.x(a) < t < s.units.x(b) for a, b in gaps)]
                    assert sorted(x[every]) == sorted(outside)  # every marked point outside a break


def test_points_are_on_the_drawn_lines():
    cfg = cfg_with((1, 3), fill=["hollow"]).set("base", noise="low")
    assert sum(points_on_ink(make_plot(cfg, seed)) for seed in range(8)) >= 10


def test_limits():
    for name, bad in (("count", [0, 5]), ("count", [2.5, 5]), ("size", [0, 4]), ("size", [5, 4])):
        with pytest.raises(ConfigError):
            cfg_with(**{name: bad})
    for name, bad in (("shape", ["diamond"]), ("fill", ["half"])):
        with pytest.raises(ConfigError, match="not among the options"):
            cfg_with(**{name: bad})
    cfg_with(count=[1, 1])
