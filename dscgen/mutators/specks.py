"""Item 123, specks: small dark dots in random places of the picture, as from a scan. Image stage, step `specks`. The
number of dots and their size are drawn; each dot is a filled disc (a square up to two pixels) of a dark grey, its
place uniform over the picture. No pixel moves, so the recorded points stay where they were."""
from PIL import Image, ImageDraw

from ..mutator import Mutator
from ..params import IntRange


def apply(scene, m):
    count, size = m.draw("count"), m.draw("size")
    w, h = scene.image.size
    xs, ys = m.rng.integers(0, w, count), m.rng.integers(0, h, count)
    greys = m.rng.integers(0, 80, count)  # how dark: from black to a dark grey

    def draw(im):
        im = im.copy()
        d = ImageDraw.Draw(im)
        mask = Image.new("1", im.size)
        stamp = ImageDraw.Draw(mask)
        for x, y, g in zip(xs, ys, greys):
            fill = (int(g),) * 3 + ((255,) if im.mode == "RGBA" else ())
            box = [int(x), int(y), int(x) + size - 1, int(y) + size - 1]
            (d.ellipse if size > 2 else d.rectangle)(box, fill=fill)
            (stamp.ellipse if size > 2 else stamp.rectangle)(box, fill=1)
        for panel in scene.panels:
            pts = panel.points
            start, end = pts.get("span", (0, len(pts["names"])))
            for name, (x, y) in zip(pts["names"], scene.image.xy[start:end], strict=True):
                if name in pts["occluded"] and 0 <= x < w and 0 <= y < h and mask.getpixel((int(x), int(y))):
                    pts["occluded"][name] = True
        return im
    scene.image.transform(draw, None)


MUTATOR = Mutator(
    number=123, _stream_id=163, key="specks", stage="image", image_step="specks", title="Specks", apply=apply,
    params={"count": IntRange(lo=1), "size": IntRange(lo=1)},
)
