"""Item 162, two-color: only black and white are left. Image stage, step `black-and-white`. The brightness of a pixel is
Pillow's grey value (0.299 R + 0.587 G + 0.114 B); the threshold lies at the share I0 of the way from the brightness
of the lightest curve (I1) to that of the plot's background (I2): I1 + I0 (I2 − I1). Pixels brighter than it become
white, the others black. No pixel moves."""
import numpy as np
from matplotlib.colors import to_rgb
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


def apply(scene, m):
    share = m.draw("share")
    colors = [line.color or c.color for c in scene.curves for line in c.lines]
    spec = scene.spec
    background = spec.facecolor or spec.rc.get("axes.facecolor", "white")
    level = threshold(share, colors, background)
    m.record("threshold", float(level))
    scene.image.transform(lambda im: binarize(im, level), None)


MUTATOR = Mutator(
    number=162, key="two-color", stage="image", image_step="black-and-white", title="Black-and-white scan", apply=apply,
    params={"share": FloatRange(lo=0, hi=1, lo_open=True, hi_open=True)},
)
