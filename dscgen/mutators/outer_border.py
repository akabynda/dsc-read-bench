"""Item 103, outer-border: a frame round the whole picture, labels included. Image stage, step `border`. The picture
is padded white by the gap (a share of its sides) plus the line's width on every side and the frame is drawn in the
outermost band, so its inner edge lies exactly the gap from the picture and nothing of the plot is covered."""
from PIL import ImageDraw

from ..mutator import Mutator
from ..params import Choice, FloatRange

COLORS = {"black": (0, 0, 0), "gray": (128, 128, 128), "blue": (0, 0, 255), "red": (255, 0, 0)}


def apply(scene, m):
    pt, color, gap = m.draw("width"), m.draw("color"), m.draw("margin")
    lw = max(1, round(pt * scene.spec.dpi / 72))  # line width in pixels
    w, h = scene.image.size
    gx, gy = round(gap * w), round(gap * h)       # the gap: a share of the picture's width (left, right) or height
    scene.image.pad(gx + lw, gy + lw, gx + lw, gy + lw)
    rgb = COLORS[color]

    def draw(im):
        im = im.copy()
        W, H = im.size
        fill = rgb + (255,) if im.mode == "RGBA" else rgb
        ImageDraw.Draw(im).rectangle([0, 0, W - 1, H - 1], outline=fill, width=lw)
        return im
    scene.image.transform(draw, None)
    m.record("width_px", lw)


MUTATOR = Mutator(
    number=103, _stream_id=138, key="outer-border", stage="image", image_step="border",
    title="A frame round the whole picture", apply=apply,
    params={"width": FloatRange(lo=0, lo_open=True), "color": Choice(tuple(COLORS)),
            "margin": FloatRange(lo=0, hi=1, hi_open=True)},
)
