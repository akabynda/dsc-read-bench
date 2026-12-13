"""Item 113, italic: a non-empty subset of symbols, axis labels and curve names is printed italic. Whole axis labels and
curve names get the group's font style. "Symbols" are the quantity symbols T, Tg, Tm, Tc, Cp, ΔH in any text except tick
numbers and, in axis labels, the letters of dq/dt; each is rewritten as mathtext (\\mathit, or \\mathbfit in bold text),
so the rest of the text stays upright. The rewrite runs at draw_labels, before tight_layout, and again at draw_final for
texts added after it; a text that already holds mathtext is left alone. Mathtext takes the font chosen by font-family
(item 109) through the drawing's rc. Mathtext has no fallback font, so a text with a character its font lacks (the
hollow exo arrows in Arial, Times New Roman or Courier New, a superscript minus in Arial or Courier New) is left as it
is and recorded under `left alone`."""
import re

from matplotlib import font_manager
from matplotlib.font_manager import weight_dict

from ..mutator import Mutator
from ..params import Subset
from ..texts import GROUPS

WHOLE = {"axis labels": "axis labels", "curve names": "curve names"}
SYMBOL = r"(?<!\w)(?P<symbol>ΔH|Tg|Tm|Tc|Cp|T)(?!\w)"
RATE = r"(?<!\w)d(?P<q>[A-Za-z])/d(?P<t>[A-Za-z])(?!\w)"  # dq/dt: d upright, the two quantities italic
PATTERNS = {False: re.compile(SYMBOL), True: re.compile(f"{RATE}|{SYMBOL}")}


def symbolize(text, bold, axis_label):
    """text with its quantity symbols as mathtext in italic (bold italic for bold text)."""
    command = r"\mathbfit" if bold else r"\mathit"

    def italic(s):
        return f"${command}{{{s}}}$"

    def sub(found):
        if found["symbol"] is not None:
            return italic(found["symbol"])
        return f"d{italic(found['q'])}/d{italic(found['t'])}"
    return PATTERNS[axis_label].sub(sub, text)


def is_bold(scene, group, artist):
    weight = scene.texts.styles[group].get("fontweight", artist.get_fontweight())
    return weight_dict.get(weight, weight) >= 600


def has_glyphs(scene, group, artist, text):
    """True when the font the artist will be drawn in (its own properties with its group's style, which is applied
    after draw_labels) has every character of text."""
    prop, style = artist.get_fontproperties().copy(), scene.texts.styles[group]
    for key, setter in (("fontfamily", prop.set_family), ("fontweight", prop.set_weight), ("fontstyle", prop.set_style)):
        if key in style:
            setter(style[key])
    charmap = font_manager.get_font(font_manager.findfont(prop)).get_charmap()
    return all(ord(c) in charmap for c in text if not c.isspace())


def apply(scene, m):
    groups = m.draw("groups")
    for group in groups:
        if group in WHOLE:
            scene.texts.style(WHOLE[group], fontstyle="italic")
    if "symbols" not in groups:
        return
    family = scene.texts.styles["axis labels"].get("fontfamily")
    if family and family[0] != "DejaVu Sans":  # \mathit in the chosen font; DejaVu Sans is mathtext's own
        name = family[0]
        scene.spec.rc.update({"mathtext.fontset": "custom", "mathtext.rm": name, "mathtext.it": f"{name}:italic",
                              "mathtext.bf": f"{name}:bold", "mathtext.bfit": f"{name}:bold:italic"})

    left_alone = set()

    def event_word_style(artist, text):
        """Style an alternate event spelling by the same rule as the text drawn initially."""
        new = symbolize(text, is_bold(scene, "event texts", artist), False)
        return new if new != text and has_glyphs(scene, "event texts", artist, text) else text
    scene.texts.event_word_style = event_word_style

    def rewrite(scene, fig, axes):
        for group in GROUPS:
            if group == "tick numbers":
                continue
            for artist in scene.texts.artists(group):
                text = artist.get_text()
                if not text or "$" in text:
                    continue
                new = symbolize(text, is_bold(scene, group, artist), group == "axis labels")
                if new == text:
                    continue
                if has_glyphs(scene, group, artist, text):
                    artist.set_text(new)
                elif text not in left_alone:
                    left_alone.add(text)
                    m.record("left alone", text)
    scene.on("draw_labels", rewrite)
    scene.on("draw_final", rewrite)


MUTATOR = Mutator(
    shared=True, number=113, _stream_id=148, key="italic", stage="draw", title="Italic", apply=apply,
    params={"groups": Subset(("symbols", "axis labels", "curve names"))},
)
