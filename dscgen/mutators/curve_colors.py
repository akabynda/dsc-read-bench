"""Item 63, curve-colors: the colors of the curves, a lone one too (the core's rule for several curves: distinct of 7,
close shades or the same; a lone curve: the look's color), come from a set drawn from a list: bright, pale, shades of
gray, one black, or shades of one color. Bright and pale curves get different colors in a random order (beyond the
set's size, random ones from it); shades run evenly from dark to light in the order of the curves (a lone curve takes
the darkest). The `colors` column is the set's name; the `color` column is read from the drawn line."""
import colorsys

import numpy as np
from matplotlib.colors import to_hex, to_rgb

from ..mutator import Mutator
from ..params import Choice

PALETTES = ("bright", "pale", "shades of gray", "one black", "shades of one color")
BRIGHT = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#bcbd22", "#17becf")  # tab10
PALE = ("#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5", "#c49c94", "#f7b6d2", "#dbdb8d", "#9edae5")  # tab20
LIGHTEST_GRAY = 0.7         # share of white in the lightest gray
LIGHTNESS = (0.2, 0.7)      # HLS lightness of the darkest and the lightest shade of one color


def different(colors, n, rng):
    """n colors of the set, different while the set lasts, in a random order; each beyond it a random one."""
    first = [colors[i] for i in rng.permutation(len(colors))[:n]]
    return first + [colors[i] for i in rng.integers(len(colors), size=max(n - len(colors), 0))]


def shades(rgb, n):
    """n shades of a color, evenly from dark to light: its hue and saturation, lightness from LIGHTNESS."""
    h, _, s = colorsys.rgb_to_hls(*rgb)
    return [to_hex(colorsys.hls_to_rgb(h, light, s)) for light in np.linspace(*LIGHTNESS, n)]


def colors_of(palette, n, rng):
    if palette == "bright":
        return different(BRIGHT, n, rng)
    if palette == "pale":
        return different(PALE, n, rng)
    if palette == "shades of gray":
        return [to_hex((v, v, v)) for v in np.linspace(0, LIGHTEST_GRAY, n)]
    if palette == "one black":
        return ["#000000"] * n
    return shades(to_rgb(BRIGHT[int(rng.integers(len(BRIGHT)))]), n)


def apply(scene, m):
    n = len(scene.curves)
    palette = m.draw("palette")
    colors = colors_of(palette, n, m.rng)
    m.record("colors", colors)
    for c, color in zip(scene.curves, colors):
        c.line_kw["color"] = color
    scene.layout["colors"] = palette


MUTATOR = Mutator(
    number=63, _stream_id=94, key="curve-colors", stage="layout", title="Colors of curves", apply=apply,
    params={"palette": Choice(PALETTES)},
)
