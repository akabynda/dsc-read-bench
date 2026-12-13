"""Item 119, caption: a caption under the picture, from a template. Image stage, step `caption`. The template, the
figure number, the substances (from `words.substances`) and the number of lines are drawn; the text is set in serif
type under the picture, left aligned, on a white band, so recorded points keep their pixels."""
from matplotlib import font_manager
from PIL import ImageDraw, ImageFont

from ..feasible import bounded, draw_from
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


def nonspace_count(text):
    return sum(map(len, text.split()))


def caption_text(scene, m):
    """Reserve enough nonspace characters for the minimum number of lines, including distinct words if possible."""
    words = scene.cfg.words["substances"]
    minimum = m.settings["lines"][0]
    longest = sorted(words, key=nonspace_count, reverse=True)

    def capacity(template, number):
        n = template.count("{substance}")
        return nonspace_count(fill(template, number, longest[:n] if n <= len(words) else words * n))

    templates = [t for t in m.settings["template"] if capacity(t, m.settings["number"][1]) >= minimum]
    if not templates:
        raise PlotFailed(f"caption: {minimum} lines need more nonspace characters than any configured caption has")
    template = draw_from(m, "template", templates)
    count = template.count("{substance}")
    number = bounded(scene, m, "number", lambda n: capacity(template, n) >= minimum,
                     "Keep enough nonspace characters for the minimum number of lines", lower=True)
    if count > len(words):
        substances = [words[i] for i in m.rng.choice(len(words), count, replace=True)]
    elif nonspace_count(fill(template, number, longest[-count:])) >= minimum:
        substances = Words().draw(m.rng, words, count)
    else:
        substances = []
        for _ in range(count):
            options = []
            for word in words:
                if word in substances:
                    continue
                chosen = [*substances, word]
                rest = [w for w in longest[:count] if w not in chosen]
                if nonspace_count(fill(template, number, [*chosen, *rest][:count])) >= minimum:
                    options.append(word)
            substances.extend(Words().draw(m.rng, options))
    m.record("substances", substances)
    return fill(template, number, substances)


def apply(scene, m):
    text = caption_text(scene, m)
    limits = scene.rules.constrain("caption", "lines", m.settings["lines"], (1, nonspace_count(text)),
                                   "Each line needs at least one of the caption's nonspace characters")
    n_lines = draw_from(m, "lines", limits)
    lines = break_lines(text, n_lines)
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
