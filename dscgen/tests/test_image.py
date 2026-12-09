"""Image-stage helpers move the recorded points with the picture; image mutators run in the order of their steps."""
import io

import numpy as np
import pytest
from PIL import Image

from dscgen import make_plot
from dscgen.image import ImageState, rotation
from dscgen.mutator import Mutator

from .helpers import ink, with_test_mutators

W, H, CX, CY = 200, 120, 63.3, 41.7


def blob_state():
    """A white image with a dark disc centered at (CX, CY), continuous pixel coordinates, and that point."""
    yy, xx = np.mgrid[0:H, 0:W] + 0.5
    a = np.clip(6 - np.hypot(xx - CX, yy - CY), 0, 1)
    buf = io.BytesIO()
    Image.fromarray((255 * (1 - a)).astype(np.uint8)).convert("RGBA").save(buf, "PNG")
    return ImageState(buf.getvalue(), np.array([[CX, CY]]))


def centroid(state):
    a = 1 - np.asarray(state.img.convert("L"), float) / 255
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]] + 0.5
    return (a * xx).sum() / a.sum(), (a * yy).sum() / a.sum()


@pytest.mark.parametrize("change", [
    lambda s: s.affine([[0.9, -0.3, 30], [0.3, 0.9, -5]]),
    lambda s: s.affine(*rotation(s.size, 25)),
    lambda s: s.resize((300, 90)),
    lambda s: s.pad(17, 9, 3, 0),
    lambda s: s.pad(-20, -10, 0, 0),
    lambda s: s.crop((10, 5, 150, 110)),
])
def test_points_follow_the_picture(change):
    s = blob_state()
    change(s)
    assert np.allclose(centroid(s), s.xy[0], atol=0.05)


def test_rotation_keeps_the_whole_image():
    matrix, size = rotation((W, H), 30)
    corners = np.array([[0, 0], [W, 0], [W, H], [0, H]], float) @ np.asarray(matrix)[:, :2].T + matrix[:, 2]
    assert corners.min() >= -1e-9 and (corners.max(axis=0) <= np.array(size) + 1e-9).all()
    assert rotation((W, H), 0)[1] == (W, H)


def test_text_bands():
    for side, size, shift in (("top", (W, H + 30), (0, 30)), ("bottom", (W, H + 30), (0, 0)),
                              ("left", (W + 30, H), (30, 0)), ("right", (W + 30, H), (0, 0))):
        s = blob_state()
        s.text_band(side, 30, "Fig. 1", fontsize=14)
        assert s.size == size and np.allclose(s.xy[0], (CX + shift[0], CY + shift[1]))
        band = 1 - np.asarray(s.img.convert("L"), float) / 255
        assert band.sum() > 30  # the disc and some letters
    with pytest.raises(ValueError, match="unknown side"):
        blob_state().text_band("middle", 10, "x")


def test_image_mutators_run_by_step_and_points_stay_on_the_plot():
    with with_test_mutators() as cfg:
        s = make_plot(cfg.only(["test-step-specks", "test-step-page", "test-step-caption"]), 1)
        assert s.info["steps"] == ["caption", "margins", "specks"]  # by step, not by number (9044, 9034, 9033)
        s = make_plot(cfg.only(["test-rotate"]).set("base", noise="low"), 4)
        a = ink(Image.open(io.BytesIO(s.output)))
        for name, (x, y) in zip(s.points["names"], s.image.xy):
            if name[0] in ("peak", "tg"):
                c, r = int(x), int(y)
                assert a[r - 2:r + 3, c - 2:c + 3].max() > 0.5, name
        from dscgen.labels import final_points
        assert all(v[3] for v in final_points(s).values())  # still inside the image


def test_image_steps_are_checked():
    with pytest.raises(ValueError, match="image_step"):
        Mutator(9901, "x", "draw", {}, lambda s, m: None, image_step="caption")
    with pytest.raises(ValueError, match="image_step"):
        Mutator(9902, "y", "image", {}, lambda s, m: None, image_step="sideways")



def test_image_steps_are_in_the_page_order():
    from dscgen.mutator import IMAGE_STEPS
    assert IMAGE_STEPS[:6] == ("caption", "page text", "neighbour", "footer", "border", "margins")
    assert IMAGE_STEPS[6:] == ("geometry", "resolution", "black-and-white", "specks", "jpeg")
