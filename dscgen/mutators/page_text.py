"""Item 120, page-text: lines of plain English text beside the picture, on some of its sides, whole or cut by the
picture's edge. Image stage, step `page text`. Columns on the left and right are added first, then strips above and
below across the widened picture, so that texts never overlap. Text is set in serif type from a small fixed list of
neutral sentences, as a running paragraph that starts at a random sentence."""
from matplotlib import font_manager
from PIL import ImageDraw, ImageFont

from ..mutator import Mutator
from ..params import Choice, IntRange
from ..scene import PlotFailed

SENTENCES = (
    "The specimens were cut from the same sheet and conditioned at room temperature for two days before the runs.",
    "Each run was repeated three times and the mean value is given together with the spread of the results.",
    "The cell was flushed with dry gas during every measurement to keep the atmosphere around the pan constant.",
    "A small mass of the sample was weighed into an aluminium pan and closed with a pierced lid.",
    "The first heating erased the thermal history, and only the second heating is used for the comparison.",
    "Differences between the batches are small and lie within the repeatability of the instrument.",
    "The baseline was recorded with two empty pans and subtracted from every curve before the analysis.",
    "These findings are in line with the observations reported earlier for materials of a similar kind.",
    "The authors thank the laboratory staff for their help with the preparation of the samples.",
    "Further details of the procedure are given in the supporting information to this article.",
    "The measured values depend on the rate of heating, and a rate of ten degrees per minute was used throughout.",
    "A longer storage of the material leads to a slow change of its properties that is discussed below.",
)
COLUMN_SHARE = 0.33  # width of a text column beside the picture, in shares of the picture's width
SIDES = ("left", "right", "top", "bottom")
MIN_SIZE = 8  # pixels


def running_text(start):
    return " ".join(SENTENCES[(start + i) % len(SENTENCES)] for i in range(len(SENTENCES)))


def wrap(words, font, width, n, more):
    """n lines of whole words that fit `width`, from the start of `words` (refilled with `more` when it runs out)."""
    lines = []
    for _ in range(n):
        line = ""
        while True:
            if not words:
                words.extend(more)
            candidate = f"{line} {words[0]}" if line else words[0]
            if font.getlength(candidate) > width or font.getbbox(candidate)[2] > width:
                if not line:
                    raise PlotFailed(f"page text: {words[0]!r} does not fit {width} px at {font.size} px")
                break
            line = candidate
            words.pop(0)
        lines.append(line)
    return lines


def long_lines(words, font, width, n, more):
    """n lines, each filled to about 1.6 times `width` so that the picture's edge cuts it."""
    lines = []
    for _ in range(n):
        line = ""
        while font.getlength(line) < 1.6 * width:
            if not words:
                words.extend(more)
            line = (line + " " + words.pop(0)).strip()
        lines.append(line)
    return lines


def typeset(more, widths, n, size, cut):
    """Try the requested lines in reading order, resetting the word stream on each smaller whole-text trial."""
    path = font_manager.findfont("DejaVu Serif")
    fit = long_lines if cut else wrap
    for pixels in range(size, MIN_SIZE - 1, -1):
        font = ImageFont.truetype(path, pixels)
        words = list(more)
        try:
            return font, [fit(words, font, width, n, more) for width in widths]
        except PlotFailed:
            if pixels == MIN_SIZE:
                raise


def apply(scene, m):
    count, n, cut = m.draw("sides"), m.draw("lines"), m.draw("cut") == "cut"
    chosen = [SIDES[i] for i in sorted(m.rng.choice(4, count, replace=False))]
    m.record("edges", chosen)
    w0, h0 = scene.image.size
    more = running_text(int(m.rng.integers(len(SENTENCES)))).split()
    col, gap = round(COLUMN_SHARE * w0), round(0.02 * w0)
    full = w0 + col * sum(side in ("left", "right") for side in chosen)
    widths = [(col if side in ("left", "right") else full) - 2 * gap for side in chosen]
    font, blocks = typeset(more, widths, n, max(MIN_SIZE, round(0.03 * h0)), cut)
    size = font.size
    m.record("font_size", size)
    step, pad = round(1.25 * size), round(0.5 * size)
    for side, lines in zip(chosen, blocks):  # columns first, then strips across the widened picture
        w, h = scene.image.size
        if side in ("left", "right"):
            height = pad + (len(lines) - 1) * step + max(font.getbbox(line)[3] for line in lines) + pad
            scene.image.pad(left=col if side == "left" else 0, right=col if side == "right" else 0,
                            bottom=max(0, height - h))
            left, top = (0 if side == "left" else w), 0
        else:
            scene.image.pad(top=len(lines) * step + size if side == "top" else 0,
                            bottom=len(lines) * step + size if side == "bottom" else 0)
            left, top = 0, (0 if side == "top" else h)

        def draw(im, side=side, lines=lines, left=left, top=top):
            im = im.copy()
            d = ImageDraw.Draw(im)
            for i, line in enumerate(lines):
                x = left + gap
                if side == "left" and cut:  # the line runs off the left edge and ends beside the picture
                    x = left + col - gap - font.getlength(line)
                d.text((x, top + pad + i * step), line, fill="black", font=font)
            return im
        scene.image.transform(draw, None)
        m.record("text", lines)


MUTATOR = Mutator(
    number=120, _stream_id=157, key="page-text", stage="image", image_step="page text",
    title="Page text round the picture", apply=apply,
    params={"sides": IntRange(lo=1, hi=4), "lines": IntRange(lo=1), "cut": Choice(("whole", "cut"))},
)
