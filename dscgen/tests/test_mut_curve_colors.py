"""Item 94, curve-colors."""
import colorsys
import csv
import io

import numpy as np
import pytest
from matplotlib.colors import to_hex, to_rgb
from PIL import Image

from dscgen import ConfigError, generate, load, make_plot
from dscgen.mutators.curve_colors import BRIGHT, PALE

from .helpers import ink
from .test_points import ink_near


def cfg_with(curves=(2, 5), **values):
    cfg = load().only(["curve-count", "curve-colors"]).set("curve-count", count=list(curves))
    return cfg.set("curve-colors", **values) if values else cfg


def points_on_ink(s, r=2, share=0.5):
    """Every peak and Tg point has ink within r pixels, at least `share` of the ink of its curve's color (pale and gray
    lines have less ink than black ones; antialiasing thins a thin line). Returns how many points were checked."""
    a = ink(Image.open(io.BytesIO(s.output)))
    n = 0
    for name, (x, y) in zip(s.points["names"], s.image.xy):
        if name[0] in ("peak", "tg"):
            want = share * (1 - min(to_rgb(s.curves[name[1]].color)))
            assert ink_near(a, x, y, r) >= want, (s.seed, name, x, y)
            n += 1
    return n


def drawn(s):
    return [to_hex(c.handle.get_color()) for c in s.curves]


def test_each_set():
    for seed in range(5):
        for palette in ("bright", "pale"):
            s = make_plot(cfg_with((3, 6), palette=[palette]), seed)
            colors = drawn(s)
            assert set(colors) <= set(BRIGHT if palette == "bright" else PALE) and len(set(colors)) == len(colors)
        s = make_plot(cfg_with((3, 6), palette=["shades of gray"]), seed)
        rgb = np.array([to_rgb(c) for c in drawn(s)])
        assert np.all(rgb == rgb[:, :1]) and rgb[0, 0] == 0  # gray, the first curve black
        assert np.allclose(np.diff(rgb[:, 0]), 0.7 / (len(rgb) - 1), atol=1 / 255)  # evenly to 70 % white
        s = make_plot(cfg_with((3, 6), palette=["one black"]), seed)
        assert set(drawn(s)) == {"#000000"}
        s = make_plot(cfg_with((3, 6), palette=["shades of one color"]), seed)
        hls = np.array([colorsys.rgb_to_hls(*to_rgb(c)) for c in drawn(s)])
        middle = hls[len(hls) // 2]  # the least rounded by 8 bits
        base = [h for h in (colorsys.rgb_to_hls(*to_rgb(b)) for b in BRIGHT)
                if min(abs(h[0] - middle[0]), 1 - abs(h[0] - middle[0])) < 0.01]  # hue is a circle
        assert len(base) == 1 and abs(middle[2] - base[0][2]) < 0.02  # the hue and saturation of a bright color
        assert np.allclose(hls[:, 1], np.linspace(0.2, 0.7, len(hls)), atol=0.01)  # dark to light, evenly


def test_every_set_is_drawn_and_named_in_the_columns(tmp_path):
    cfg = cfg_with((2, 4))
    out = generate(cfg, 30, 10, tmp_path / "set")
    rows = list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))
    assert {r["colors"] for r in rows} == {"bright", "pale", "shades of gray", "one black", "shades of one color"}
    for seed in (10, 11, 12, 13):
        s = make_plot(cfg, seed)
        for r in (r for r in rows if int(r["seed"]) == seed):
            assert r["colors"] == s.runs["curve-colors"].values["palette"][0]
            assert r["color"] == drawn(s)[int(r["curve"])]


def test_more_curves_than_the_set():
    for seed in range(4):
        s = make_plot(cfg_with((12, 12), palette=["bright"]), seed)
        colors = drawn(s)
        assert len(set(colors[:9])) == 9 and set(colors) <= set(BRIGHT)


def test_a_lone_curve_takes_a_color_of_the_set():
    for seed in range(4):
        for palette, allowed in (("bright", BRIGHT), ("pale", PALE), ("shades of gray", ("#000000",)),
                                 ("one black", ("#000000",))):
            s = make_plot(cfg_with((1, 1), palette=[palette]), seed)
            assert drawn(s)[0] in allowed and s.layout["colors"] == palette
        s = make_plot(cfg_with((1, 1), palette=["shades of one color"]), seed)
        _, light, _ = colorsys.rgb_to_hls(*to_rgb(drawn(s)[0]))
        assert abs(light - 0.2) < 0.01  # the darkest shade


def test_points_are_on_the_drawn_lines():
    cfg = cfg_with((2, 4)).set("base", noise="low")
    for palette in ("pale", "shades of gray"):
        assert sum(points_on_ink(make_plot(cfg.set("curve-colors", palette=[palette]), seed)) for seed in range(4)) >= 8


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        cfg_with(palette=["neon"])
    with pytest.raises(ConfigError, match="non-empty list"):
        cfg_with(palette=[])
