"""The image stage: the saved PNG, changes to its pixels, and the file format it is written in.

Every change of the raster goes through ImageState.transform with a matching map of pixel points, so the recorded
points (axes corners, event points) stay on what they mark. With no change and PNG output the bytes are those
matplotlib saved.
"""
import io

import numpy as np
from PIL import Image

FORMATS = {"png": ".png", "jpeg": ".jpg"}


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
