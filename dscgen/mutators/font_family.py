"""Item 109, font-family: every text is set in a font chosen from a list. The font is set on every text group before
anything is measured (the title also through spec.title_kw, which the title's wrapping measures with); a glyph the font
lacks comes from DejaVu Sans. A font that is not installed is a config error, not a silent substitute."""
from matplotlib import font_manager

from ..mutator import Mutator
from ..params import Choice
from ..texts import GROUPS

FAMILIES = ("Arial", "Times New Roman", "Courier New", "DejaVu Sans")
FALLBACK = "DejaVu Sans"


def missing(names):
    installed = {f.name for f in font_manager.fontManager.ttflist}
    return [n for n in names if n not in installed]


def check(settings):
    if settings["on"] and (bad := missing(settings["family"])):
        return f"font not installed: {bad}"


def apply(scene, m):
    family = m.draw("family")
    chain = [family] if family == FALLBACK else [family, FALLBACK]
    for group in GROUPS:
        scene.texts.style(group, fontfamily=chain)
    scene.spec.title_kw["fontfamily"] = chain


MUTATOR = Mutator(
    shared=True, number=109, _stream_id=144, key="font-family", stage="draw", title="Font", apply=apply, check=check,
    params={"family": Choice(FAMILIES)},
)
