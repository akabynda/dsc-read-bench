"""Item 85, plot-title-visible: the title over the plot is made from a template drawn from a list, or there is none.
The template goes into the core's title (draw.Title.template): {substance} becomes a word drawn from the shared list
words.substances, {mass} the curves' masses and {rate} their rates, as the core's fields write them ({masses},
{rates}: in the plot's number style, one rate if all are equal). In two lines the title breaks after its comma, else at
the space nearest its middle; a title of one word stays on one line. "none" leaves the title empty, so the axes take
its room."""
from ..mutator import Mutator
from ..params import Choice

TEMPLATES = ("none", "DSC curve", "DSC thermogram of {substance}", "{substance}", "{substance}, {mass} mg",
             "{substance}, {rate} K/min")
FIELDS = {"{mass}": "{masses}", "{rate}": "{rates}"}  # the item's names -> the core title's fields


def two_lines(text):
    """The text broken into two lines after its first comma, else at the space nearest its middle; unchanged if it has
    neither."""
    if ", " in text:
        i = text.index(", ")
        return f"{text[:i + 1]}\n{text[i + 2:]}"
    spaces = [i for i, ch in enumerate(text) if ch == " "]
    if not spaces:
        return text
    i = min(spaces, key=lambda k: abs(k - len(text) / 2))
    return f"{text[:i]}\n{text[i + 1:]}"


def apply(scene, m):
    title = scene.spec.title
    template = m.draw("template")
    if title is None:
        return
    if template == "none":
        title.template = ""
        return
    lines = m.draw("lines")
    text = template
    if "{substance}" in text:
        words = scene.cfg.words["substances"]
        word = words[int(m.rng.integers(len(words)))]
        m.record("substance", word)
        text = text.replace("{substance}", word.replace("{", "{{").replace("}", "}}"))
    for name, field in FIELDS.items():
        text = text.replace(name, field)
    title.template = two_lines(text) if lines == "two" else text


MUTATOR = Mutator(
    number=85, _stream_id=118, key="plot-title-visible", stage="draw", title="Title", apply=apply,
    params={"template": Choice(TEMPLATES), "lines": Choice(("one", "two"))},
)
