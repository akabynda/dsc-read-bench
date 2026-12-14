"""Item 118, page-margins: each side of the picture gets a white margin, or loses a strip. Image stage, step `margins`.
Four numbers a are drawn, one per side, in shares of the picture's width (left, right) or height (top, bottom); a ≥ 0
adds a white margin of that width, a < 0 cuts a strip |a| wide with whatever lay in it. Rows keep their truths.
The masks account for cropped points. The `inside_image` flags refer to the final canvas, which can grow on rotation."""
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
    points = getattr(scene, "points", None)
    if min(left, top, right, bottom) < 0 and points and ("box_tl",) in points["names"]:
        # Earlier page steps only translate the PNG. Keep its half-open crop (left, top, right, bottom)
        # in the source pixel grid, y down, before a rotation can expand the canvas.
        i = points["names"].index(("box_tl",))
        x, y = map(round, scene.image.xy[i] - points["xy"][i])
        w, h = scene.image.size
        width, height = scene.geometry["size"]
        scene.image._source_box = max(0, -x), max(0, -y), min(width, w - x), min(height, h - y)


MUTATOR = Mutator(
    number=118, _stream_id=154, key="page-margins", stage="image", image_step="margins", title="Edge of the picture",
    apply=apply,
    params={"margin": FloatRange(lo=-0.5, lo_open=True)},
)
