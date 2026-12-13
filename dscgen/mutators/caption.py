"""Item 119, caption: a caption under the picture, from a template. Image stage, step `caption`. The template, the
figure number, the substances (from `words.substances`) and the number of lines are drawn; the text is set in serif
type under the picture, left aligned, on a white band, so recorded points keep their pixels."""
from matplotlib import font_manager
from PIL import ImageDraw, ImageFont

from ..mutator import Mutator
from ..params import Choice, IntRange, Words
from ..scene import PlotFailed

TEMPLATES = ("Figure {n}. DSC thermogram of {substance}.", "Fig. {n}. DSC curves of {substance} and {substance}.")


def break_lines(text, n):
    """Exactly n nonempty lines, preferring word boundaries and preserving nonspace characters."""
    words = text.split()
    characters = sum(map(len, words))
    if n > characters:
        raise PlotFailed(f"caption: {n} nonempty lines exceed {characters} nonspace characters")
    if n > len(words):
        # Keep every word boundary; split the longest remaining fragment only when needed.
        while len(words) < n:
            i = max(range(len(words)), key=lambda j: len(words[j]))
            word = words[i]
            cut = (len(word) + 1) // 2
            words[i:i + 1] = [word[:cut], word[cut:]]
        return words
    lines = []
    for k in range(n, 0, -1):
        target = len(" ".join(words)) / k
        take = 1
        while take < len(words) - (k - 1) and len(" ".join(words[:take + 1])) - target <= target - len(" ".join(words[:take])):
            take += 1
        lines.append(" ".join(words[:take]))
        words = words[take:]
    return lines


def fill(template, number, substances):
    text = template.replace("{n}", str(number))
    for s in substances:
        text = text.replace("{substance}", s, 1)
    return text


def apply(scene, m):
    template, number = m.draw("template"), m.draw("number")
    words = scene.cfg.words["substances"]
    count = template.count("{substance}")
    substances = (Words().draw(m.rng, words, count) if count <= len(words)
                  else [words[i] for i in m.rng.choice(len(words), count, replace=True)])
    n_lines = m.draw("lines")
    m.record("substances", substances)
    lines = break_lines(fill(template, number, substances), n_lines)
    w, h = scene.image.size
    size = max(8, round(0.03 * h))
    font_path = font_manager.findfont("DejaVu Serif")
    left = round(0.02 * w)
    while True:
        font = ImageFont.truetype(font_path, size)
        if all(left + font.getbbox(line)[0] >= 0 and font.getbbox(line)[2] <= w - 2 * left for line in lines):
            break
        if size == 8:
            raise PlotFailed("caption: the selected lines do not fit the image at an 8-pixel font")
        size -= 1
    step = round(1.25 * size)
    band = round(len(lines) * step + size)
    scene.image.pad(bottom=band)

    def draw(im):
        im = im.copy()
        d = ImageDraw.Draw(im)
        for i, line in enumerate(lines):
            d.text((left, h + round(0.5 * size) + i * step), line, fill="black", font=font)
        return im
    scene.image.transform(draw, None)
    m.record("text", lines)
    m.record("font_size", size)


MUTATOR = Mutator(
    number=119, _stream_id=156, key="caption", stage="image", image_step="caption", title="Caption under the picture",
    apply=apply,
    params={"template": Choice(TEMPLATES), "number": IntRange(lo=1), "lines": IntRange(lo=1)},
)
