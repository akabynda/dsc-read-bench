"""Item 118, page-margins: each side of the picture gets a white margin, or loses a strip. Image stage, step `margins`.
Four numbers a are drawn, one per side, in shares of the picture's width (left, right) or height (top, bottom); a ≥ 0
adds a white margin of that width, a < 0 cuts a strip |a| wide with whatever lay in it. Rows stay with their truths
when a point is cut away; the `inside_image` flags tell."""
from ..mutator import Mutator
from ..params import FloatRange
from ..scene import PlotFailed


def apply(scene, m):
    left, right, top, bottom = (m.draw("margin") for _ in range(4))
    w, h = scene.image.size
    pads = round(left * w), round(top * h), round(right * w), round(bottom * h)
    if w + pads[0] + pads[2] < 1 or h + pads[1] + pads[3] < 1:
        raise PlotFailed(f"page-margins: margins {(left, right, top, bottom)} leave no pixel after rounding "
                         f"on a {w} by {h} image")
    scene.image.pad(*pads)


MUTATOR = Mutator(
    number=118, _stream_id=154, key="page-margins", stage="image", image_step="margins", title="Edge of the picture",
    apply=apply,
    params={"margin": FloatRange(lo=-0.5, lo_open=True)},
)
