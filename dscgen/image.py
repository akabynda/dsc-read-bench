"""The image stage: the saved PNG, changes to its pixels, and the file format it is written in.

Every change of the raster goes through ImageState.transform with a matching map of pixel points, so the recorded
points (axes corners, event points) stay on what they mark. With no change and PNG output the bytes are those
matplotlib saved. The helpers affine, resize, pad, crop and text_band change the raster and map the points with it;
pixel coordinates are continuous, pixel edges on whole numbers, as Pillow's transforms take them.

Image-stage mutators run in the order of IMAGE_STEPS (dscgen.mutator), each declaring its step: first the steps that
put the page together, then geometry, resolution, black-and-white, specks and the encoding.
"""
import io

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FORMATS = {"png": ".png", "jpeg": ".jpg"}
SIDES = ("left", "right", "top", "bottom")


def rotation(size, degrees, expand=True):
    """(matrix, new size) of a rotation of an image of `size` by `degrees` counterclockwise about its center; with
    expand the new image holds the whole rotated one. matrix is the 2 × 3 forward map for ImageState.affine."""
    w, h = size
    t = np.radians(degrees)
    A = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])  # y points down: counterclockwise on screen
    new = (int(np.ceil(abs(w * A[0, 0]) + abs(h * A[0, 1]) - 1e-9)),
           int(np.ceil(abs(w * A[1, 0]) + abs(h * A[1, 1]) - 1e-9))) if expand else (w, h)
    b = np.array(new) / 2 - A @ (np.array([w, h]) / 2)
    return np.column_stack([A, b]), new


def _font(size):
    from matplotlib import font_manager
    return ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)


class ImageState:
    def __init__(self, png, points):
        self.png = png                  # bytes saved by matplotlib
        self.xy = points.copy()         # (N, 2) pixel points, continuous, origin top-left, y down
        self._img = None
        self.changed = False
        self.format = "png"             # output format: a key of FORMATS
        self.save_kw = {}               # keyword arguments of PIL's save, for example quality for JPEG

    @property
    def img(self):
        """The raster as a PIL image, decoded on first use."""
        if self._img is None:
            self._img = Image.open(io.BytesIO(self.png))
            self._img.load()
        return self._img

    @property
    def size(self):
        return self.img.size

    def transform(self, image_fn, point_fn):
        """Change the raster: image_fn(PIL image) -> PIL image. point_fn((N, 2) array) -> (N, 2) array maps every point
        the same way; give None only when no pixel moves (colors, noise, specks)."""
        self._img = image_fn(self.img)
        if point_fn is not None:
            self.xy = np.asarray(point_fn(self.xy.copy()), float).reshape(-1, 2)
        self.changed = True

    @property
    def ext(self):
        return FORMATS[self.format]

    def affine(self, matrix, size=None, fill="white", resample=Image.BICUBIC):
        """Map the raster by the 2 × 3 forward matrix [[a, b, c], [d, e, f]]: x' = a x + b y + c, y' = d x + e y + f,
        into an image of `size` (default the same); uncovered pixels take `fill`."""
        M = np.asarray(matrix, float).reshape(2, 3)
        A, b = M[:, :2], M[:, 2]
        inv = np.linalg.inv(A)
        b_inv = -inv @ b
        data = (inv[0, 0], inv[0, 1], b_inv[0], inv[1, 0], inv[1, 1], b_inv[1])
        size = tuple(size) if size is not None else self.size
        self.transform(lambda im: im.transform(size, Image.AFFINE, data, resample=resample, fillcolor=fill),
                       lambda xy: xy @ A.T + b)

    def resize(self, size, resample=Image.BICUBIC):
        """Scale the raster to `size` (width, height); points scale with it."""
        w, h = self.size
        scale = np.array([size[0] / w, size[1] / h])
        self.transform(lambda im: im.resize(tuple(size), resample), lambda xy: xy * scale)

    def pad(self, left=0, top=0, right=0, bottom=0, fill="white"):
        """Add pixels on each side (a negative number cuts that many off); points move with the picture."""
        w, h = self.size
        new = (w + left + right, h + top + bottom)
        if new[0] <= 0 or new[1] <= 0:
            raise ValueError(f"padding {left, top, right, bottom} leaves no image of {w} × {h}")

        def image_fn(im):
            out = Image.new(im.mode, new, fill)
            out.paste(im, (left, top))
            return out
        self.transform(image_fn, lambda xy: xy + np.array([left, top]))

    def crop(self, box):
        """Keep the pixels of box (left, top, right, bottom); parts of it outside the image are white."""
        left, top, right, bottom = box
        w, h = self.size
        self.pad(-left, -top, right - w, bottom - h)

    def text_band(self, side, height, text, fontsize=12, color="black", fill="white"):
        """Add a band `height` pixels deep on a side, with the text centered in it (on the left and right sides it
        runs bottom to top and top to bottom). Points move with the picture."""
        if side not in SIDES:
            raise ValueError(f"unknown side {side!r}; sides are {SIDES}")
        w, h = self.size
        long = w if side in ("top", "bottom") else h
        band = Image.new("RGBA", (long, height), fill)
        ImageDraw.Draw(band).text((long / 2, height / 2), text, fill=color, font=_font(fontsize), anchor="mm")
        band = {"top": band, "bottom": band, "left": band.rotate(90, expand=True),
                "right": band.rotate(-90, expand=True)}[side]
        pads = {"left": (height, 0, 0, 0), "top": (0, height, 0, 0), "right": (0, 0, height, 0),
                "bottom": (0, 0, 0, height)}[side]
        self.pad(*pads, fill=fill)
        at = {"left": (0, 0), "top": (0, 0), "right": (w, 0), "bottom": (0, h)}[side]
        self.transform(lambda im: _paste(im, band, at), None)

    def encode(self):
        """The bytes of the output file."""
        if self.format not in FORMATS:
            raise ValueError(f"unknown image format {self.format!r}; formats are {list(FORMATS)}")
        if not self.changed and self.format == "png" and not self.save_kw:
            return self.png
        img = self.img
        if self.format == "jpeg":
            img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, self.format.upper(), **self.save_kw)
        return buf.getvalue()


def _paste(im, band, at):
    im = im.copy()
    im.paste(band.convert(im.mode), at)
    return im
