"""Item 58, exo-spelling: the word of the exo note, "exo" in the base, is chosen from exo, Exo, EXO, exotherm and
Exothermic; the word for the endo side is spelled the same way (endo, Endo, ENDO, endotherm, Endothermic)."""
from ..mutator import Mutator
from ..params import Choice

WORDS = {"exo": "endo", "Exo": "Endo", "EXO": "ENDO", "exotherm": "endotherm", "Exothermic": "Endothermic"}


def apply(scene, m):
    word = m.draw("word")
    scene.spec.exo.words = {"exo": word, "endo": WORDS[word]}


MUTATOR = Mutator(
    number=58, _stream_id=84, key="exo-spelling", stage="draw", title="Spelling of the word exo", apply=apply,
    params={"word": Choice(tuple(WORDS))},
)
