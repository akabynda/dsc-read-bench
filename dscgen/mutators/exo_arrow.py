"""Item 59, exo-arrow: the side is shown by the words up and down, a thin arrow, a hollow arrow or a sign (> or < in a
label read bottom to top, ^ or v in a horizontal one). With an arrow the word exo or endo stands beside it or is left
out, and without the word the arrow alone points to where heat is given off; a sign always keeps the word."""
from ..draw import EXO_FORMS
from ..mutator import Mutator
from ..params import Choice

ARROWS = ("thin arrow", "hollow arrow")
WITH_WORD = ("with word", "without word")


def apply(scene, m):
    note = scene.spec.exo
    note.form = m.draw("form")
    if note.form in ARROWS:
        note.with_word = m.draw("with_word") == "with word"


MUTATOR = Mutator(
    number=59, _stream_id=85, key="exo-arrow", stage="draw", title="Arrow of the exo note", apply=apply,
    params={"form": Choice(EXO_FORMS), "with_word": Choice(WITH_WORD)},
)
