"""Item 90, footer: a small line of print along some edges of the picture, the name of the instrument's program or a
publisher's line. Image stage, step `footer`. Each chosen edge gets a white strip, so no plot ink is covered: on the left
and right the line runs sideways, rotated, along the strip; at the bottom it is straight, at the left or the right
corner."""
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from ..mutator import Mutator
from ..params import Choice, IntRange

TEXTS = ("STARe SW", "Universal Analysis", "Proteus", "Pyris", "Downloaded from …", "Published on …",
         "© … All rights reserved")
SIDES = ("left", "right", "bottom")
SITES = ("www.thermo-journals.example.org", "journals.example.com", "link.example.net")
MONTHS = ("January", "March", "May", "July", "September", "November")
YEARS = tuple(range(2006, 2025))
HOLDERS = ("the Authors", "Thermal Press Ltd", "Example Publishing")
TINT = (90, 90, 90)  # dark grey print


def fill(text, rng):
    """The dots of the item's lines made words: a site, a date, a year and holder, from short fixed lists."""
    if text == "Downloaded from …":
        return f"Downloaded from {SITES[rng.integers(len(SITES))]}"
    if text == "Published on …":
        return f"Published on {rng.integers(1, 29)} {MONTHS[rng.integers(len(MONTHS))]} {YEARS[rng.integers(len(YEARS))]}"
    if text == "© … All rights reserved":
        return f"© {YEARS[rng.integers(len(YEARS))]} {HOLDERS[rng.integers(len(HOLDERS))]}. All rights reserved."
    return text


def strip(im, side, thickness, text, font, corner):
    """`im` already holds the white strip; draw `text` in it: along the left or right strip rotated (bottom to top on
    the left, top to bottom on the right), in the bottom strip straight at its left or right corner."""
    im = im.copy()
    w, h = im.size
    box = font.getbbox(text, anchor="ls")
    tw, th = box[2] - box[0], -box[1]
    # Antialias the text against the strip's opaque white background.
    layer = Image.new("RGBA", (tw + 2, thickness), "white")
    ImageDraw.Draw(layer).text((1, (thickness + th) // 2), text, fill=TINT + (255,), font=font, anchor="ls")
    if side == "bottom":
        x = int(0.01 * w) if corner == "left" else w - layer.width - int(0.01 * w)
        im.paste(layer, (x, h - thickness))
    elif side == "left":
        layer = layer.rotate(90, expand=True)
        im.paste(layer, (0, (h - layer.height) // 2))
    else:
        layer = layer.rotate(-90, expand=True)
        im.paste(layer, (w - thickness, (h - layer.height) // 2))
    return im


def apply(scene, m):
    count = m.draw("lines")
    sides = m.settings["side"]
    count = min(count, len(sides))
    chosen = [sides[i] for i in m.rng.choice(len(sides), count, replace=False)]
    m.record("edges", chosen)
    w, h = scene.image.size
    size = max(6, round(0.02 * min(w, h)))
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)
    thickness = round(1.7 * size)
    for side in chosen:
        text = fill(m.draw("text"), m.rng)
        corner = ("left", "right")[int(m.rng.integers(2))] if side == "bottom" else None
        pads = {"left": (thickness, 0, 0, 0), "right": (0, 0, thickness, 0), "bottom": (0, 0, 0, thickness)}[side]
        scene.image.pad(*pads)
        scene.image.transform(lambda im, side=side, text=text, corner=corner: strip(im, side, thickness, text, font,
                                                                                    corner), None)
        m.record("printed", text)


MUTATOR = Mutator(
    number=90, _stream_id=124, key="footer", stage="image", image_step="footer", title="A small line along an edge",
    apply=apply,
    params={"side": Choice(SIDES), "text": Choice(TEXTS), "lines": IntRange(lo=1, hi=3)},
)
