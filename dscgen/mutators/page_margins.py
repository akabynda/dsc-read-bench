"""Item 154, page-margins: each side of the picture gets a white margin, or loses a strip. Image stage, step `margins`.
Four numbers a are drawn, one per side, in shares of the picture's width (left, right) or height (top, bottom); a ≥ 0
adds a white margin of that width, a < 0 cuts a strip |a| wide with whatever lay in it. Rows stay with their truths
when a point is cut away; the `inside_image` flags tell."""
from ..mutator import Mutator
from ..params import FloatRange


def apply(scene, m):
    left, right, top, bottom = (m.draw("margin") for _ in range(4))
    w, h = scene.image.size
    scene.image.pad(round(left * w), round(top * h), round(right * w), round(bottom * h))


MUTATOR = Mutator(
    number=154, key="page-margins", stage="image", image_step="margins", title="Edge of the picture", apply=apply,
    params={"margin": FloatRange(lo=-0.5, lo_open=True)},
)
