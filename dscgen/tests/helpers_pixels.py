"""Pixel and axes-box checks shared by mutator tests."""
import io

import numpy as np
from matplotlib.colors import to_rgb
from PIL import Image

from dscgen.labels import final_points

from .helpers import ink


def tops_on_ink(image, points):
    """How many of the pixel points (x, y, color of their curve) lie within 2 px of at least half the ink of that color
    (light shades of the close colors have little ink); image: PNG bytes or a path."""
    a = ink(Image.open(io.BytesIO(image) if isinstance(image, bytes) else image))
    for x, y, color in points:
        col, row = int(np.floor(x)), int(np.floor(y))
        full = 1 - min(to_rgb(color))
        assert a[max(row - 2, 0):row + 3, max(col - 2, 0):col + 3].max() > 0.5 * full, (x, y, color)
    return len(points)


def check_on_ink(scene):
    """The peak or Tg point of every drawn event lies in the image and on ink of its curve's color."""
    points = [(x, y, scene.curves[name[1]].color) for name, (x, y, _, inside) in final_points(scene).items()
              if name[0] in ("peak", "tg") and inside]
    assert points
    tops_on_ink(scene.output, points)
    return len(points)


def blue(s):
    """Pixels of the plain style's blue line."""
    a = np.asarray(Image.open(io.BytesIO(s.output)).convert("RGB"), float)
    return (a[..., 2] - a[..., 0] > 60) & (a[..., 2] > 120)


def box(s):
    pts = dict(zip(s.points["names"], s.image.xy))
    return pts[("box_tl",)][0], pts[("box_tr",)][0], pts[("box_tl",)][1], pts[("box_bl",)][1]


def in_box(scene):
    """The box corners and event points as shares of the main axes box, from its top-left corner: the drawing, whatever
    the layout. The corners of boxes drawn over the plot (a legend: points named cover_*) keep their size in pixels
    and are left out."""
    xy, names = scene.image.xy, scene.points["names"]
    tl, br = xy[names.index(("box_tl",))], xy[names.index(("box_br",))]
    keep = [i for i, name in enumerate(names) if not name[0].startswith("cover")]
    return (xy[keep] - tl) / (br - tl)
