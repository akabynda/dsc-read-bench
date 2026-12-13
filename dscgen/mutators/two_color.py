"""Item 122, two-color: only black and white are left. Image stage, step `black-and-white`. The brightness of a pixel is
Pillow's grey value (0.299 R + 0.587 G + 0.114 B); the threshold lies at the share I0 of the way from the brightness
of the lightest curve (I1) to that of the plot's background (I2): I1 + I0 (I2 − I1). Pixels brighter than it become
white, the others black. No pixel moves."""
import numpy as np
from matplotlib.colors import to_rgb, to_rgba
from PIL import Image

from ..mutator import Mutator
from ..params import FloatRange


def brightness(color):
    """Pillow's grey value (0..255) of a matplotlib color."""
    r, g, b = (255 * v for v in to_rgb(color))
    return 0.299 * r + 0.587 * g + 0.114 * b


def threshold(share, curve_colors, background):
    """The binarization threshold: the share of the way from the lightest curve to the background."""
    lightest = max(brightness(c) for c in curve_colors)
    return lightest + share * (brightness(background) - lightest)


def binarize(im, level):
    """Black and white in the image's own mode: grey values above `level` white, the rest black."""
    grey = np.asarray(im.convert("L"))
    out = Image.fromarray(np.where(grey > level, 255, 0).astype(np.uint8))
    if im.mode == "RGBA":  # keep the alpha channel as it was
        out = Image.merge("RGBA", (out, out, out, im.getchannel("A")))
    return out.convert(im.mode) if out.mode != im.mode else out


def over(color, background):
    """Rendered RGB of an RGBA foreground over an opaque background."""
    rgba = np.asarray(to_rgba(color))
    return rgba[:3] * rgba[3] + np.asarray(to_rgb(background)) * (1 - rgba[3])


def axes_background(ax):
    """Axes face over its figure; transparent twins and strips use their containing frame's face."""
    background = over(ax.figure.get_facecolor(), "white")
    center = ax.bbox.get_points().mean(axis=0)
    for candidate in ax.figure.axes:
        if candidate is ax:
            if ax.patch.get_visible():
                background = over(ax.get_facecolor(), background)
            break
        if candidate.get_visible() and candidate.patch.get_visible() and candidate.bbox.contains(*center):
            background = over(candidate.get_facecolor(), background)
    return background


def rendered_colors(scene):
    """DSC line colors and their backgrounds, from the final artists in every panel."""
    for panel in scene.panels:
        for curve in panel.curves:
            for line in curve.lines:
                handle = line.handle
                if handle is not None and handle.get_visible():
                    background = axes_background(handle.axes)
                    color = to_rgba(handle.get_color(), alpha=handle.get_alpha())
                    yield over(color, background), background


def apply(scene, m):
    share = m.draw("share")
    color, background = max(rendered_colors(scene), key=lambda pair: brightness(pair[0]))
    level = threshold(share, [color], background)
    m.record("threshold", float(level))
    scene.image.transform(lambda im: binarize(im, level), None)


MUTATOR = Mutator(
    number=122, _stream_id=162, key="two-color", stage="image", image_step="black-and-white",
    title="Black-and-white scan", apply=apply,
    params={"share": FloatRange(lo=0, hi=1, lo_open=True, hi_open=True)},
)
