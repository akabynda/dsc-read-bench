"""Item 112, letter-case: the words of the axis labels are set in capitals, units unchanged. It covers the names of the
two axes, the words around the unit (the "in" of an "in" separator) and the exo note wherever it stands, built from its
fields: its words and the words up and down. Notation stays as it is: units, symbols such as T and dq/dt, arrows and
the signs "^" and "v"."""
import re
from dataclasses import dataclass, fields

from ..draw import ExoNote
from ..mutator import Mutator

PLACEHOLDER = re.compile(r"(\{[a-z]+\})")
SYMBOLS = ("T", "dq/dt", "Tg", "Tm", "Tc", "Cp", "ΔH")  # notation, like units


@dataclass
class CapitalExo(ExoNote):
    """The exo note with its words, and up and down, in capitals; the marks of arrows and signs keep their form."""

    def text(self, rotation=0):
        loud = {side: word.upper() for side, word in self.words.items()}
        text = ExoNote(**{**{f.name: getattr(self, f.name) for f in fields(ExoNote)}, "words": loud}).text(rotation)
        return re.sub(r"\b(up|down)\b", lambda m: m.group().upper(), text) if self.form == "word" else text


def capital_words(text):
    """text with its words in capitals; a symbol stays."""
    return " ".join(w if w in SYMBOLS else w.upper() for w in text.split(" "))


def capital_template(template):
    """A label template with its words in capitals and its {fields} as they are."""
    return "".join(p if PLACEHOLDER.fullmatch(p) else p.upper() for p in PLACEHOLDER.split(template))


def apply(scene, m):
    spec = scene.spec
    for label in (spec.xlabel, spec.ylabel):
        label.name = label.name and capital_words(label.name)
        label.template = capital_template(label.template)
        label.exo_template = capital_template(label.exo_template)
        if label.exo is not None and label.exo != spec.exo.label_text:  # an exo text a mutator wrote itself
            label.exo = label.exo.upper()
    note = spec.exo
    spec.exo = CapitalExo(**{f.name: getattr(note, f.name) for f in fields(ExoNote)})


MUTATOR = Mutator(
    number=112, _stream_id=147, key="letter-case", stage="draw", title="Capital letters", apply=apply, params={},
)
