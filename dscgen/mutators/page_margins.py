"""Item 118, page-margins: each side of the picture gets a white margin, or loses a strip. Image stage, step `margins`.
Four numbers a are drawn, one per side, in shares of the picture's width (left, right) or height (top, bottom); a ≥ 0
adds a white margin of that width, a < 0 cuts a strip |a| wide with whatever lay in it. Rows keep their truths.
The `inside_image` flags refer to the final canvas, which can grow on rotation."""
from ..feasible import bounded
from ..mutator import Mutator
from ..params import FloatRange


def margins(scene, m, pixels, first, second):
    """Both opposite sides use the original dimension and round independently."""
    reason = f"Smaller margins leave no pixel after rounding on a {pixels} px side"

    def fits(a, b):
        return pixels + round(a * pixels) + round(b * pixels) >= 1

    a = bounded(scene, m, "margin", lambda x: fits(x, m.settings["margin"][1]), reason, lower=True, side=first)
    b = bounded(scene, m, "margin", lambda x: fits(a, x), reason, lower=True, side=second)
    return round(a * pixels), round(b * pixels)


def apply(scene, m):
    w, h = scene.image.size
    left, right = margins(scene, m, w, "left", "right")
    top, bottom = margins(scene, m, h, "top", "bottom")
    scene.image.pad(left, top, right, bottom)


MUTATOR = Mutator(
    number=118, _stream_id=154, key="page-margins", stage="image", image_step="margins", title="Edge of the picture",
    apply=apply,
    params={"margin": FloatRange(lo=-0.5, lo_open=True)},
)
