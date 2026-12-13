"""Item 68, name-text: the curves' names (the core's Curve 1, Sample A or 1 for several curves; a lone curve has none)
are replaced by names of a kind drawn for the plot, a lone curve named too: letters, numbers, substances (different
words of the shared list cfg.words["substances"]), compositions (one word of that list and a share in percent) or
times in minutes, the numbers different integers drawn from [A, B]. A name changes in the curve's name, its legend
label and the legend's line label alike."""
from ..feasible import draw_from
from ..mutator import Mutator
from ..params import Choice, IntRange
from ..scene import PlotFailed
from ..stages import letters

KINDS = ("letter", "number", "substance", "composition", "time")
UNITS = {"composition": "wt%", "time": "min"}


def check(settings):
    if "composition" in settings["kind"] and settings["numbers"][1] > 100:
        return f"numbers: B = {settings['numbers'][1]} is above 100, the limit for compositions"


def warn(settings, cfg):
    """Some kinds may run out of distinct names at the largest curve count."""
    curves = cfg.mutators.get("curve-count", {})
    if not curves.get("on"):
        return []
    most, out = curves["count"][1], []
    words = len(cfg.words.get("substances", []))
    if "substance" in settings["kind"] and words < most:
        out.append(f"curve-count draws up to {most} curves, the substance list has {words} words")
    a, b = settings["numbers"]
    if {"composition", "time"} & set(settings["kind"]) and b - a + 1 < most:
        out.append(f"curve-count draws up to {most} curves, numbers [{a}, {b}] hold {b - a + 1} integers")
    return out


def different_integers(m, n):
    a, b = m.settings["numbers"]
    values = [a + int(i) for i in m.rng.choice(b - a + 1, n, replace=False)]
    m.record("numbers", values)
    return values


def words_of(scene, m, k):
    words = scene.cfg.words["substances"]
    drawn = [words[int(i)] for i in m.rng.choice(len(words), k, replace=False)]
    m.record("substances", drawn)
    return drawn


def names_of(scene, m, kind, n):
    if kind == "letter":
        return [letters(i).lower() for i in range(n)]
    if kind == "number":
        return [str(i + 1) for i in range(n)]
    if kind == "substance":
        return words_of(scene, m, n)
    prefix = f"{words_of(scene, m, 1)[0]} " if kind == "composition" else ""
    return [f"{prefix}{v} {UNITS[kind]}" for v in different_integers(m, n)]


def rename(c, name):
    """The curve's new name, in its legend label and its line's label too where they show it."""
    c.name = name
    if c.label:
        c.label = name
    if c.line_kw.get("label"):
        c.line_kw["label"] = name


def apply(scene, m):
    n = len(scene.curves)
    words = len(scene.cfg.words["substances"])
    a, b = m.settings["numbers"]
    kinds = [k for k in m.settings["kind"] if (k != "substance" or n <= words)
             and (k not in UNITS or n <= b - a + 1)]
    if not kinds:
        reasons = []
        if "substance" in m.settings["kind"]:
            reasons.append(f"{n} curves need {n} different substances, the list has {words}")
        if any(k in UNITS for k in m.settings["kind"]):
            reasons.append(f"{n} curves need {n} different integers, numbers [{a}, {b}] hold {b - a + 1}")
        raise PlotFailed("name-text: " + ", ".join(reasons))
    if kinds != m.settings["kind"]:
        m.record("available_kinds", kinds)
    for c, name in zip(scene.curves, names_of(scene, m, draw_from(m, "kind", kinds), n)):
        rename(c, name)


MUTATOR = Mutator(
    number=68, _stream_id=99, key="name-text", stage="layout", title="Text of curve names",
    apply=apply, check=check, warn=warn,
    params={"kind": Choice(KINDS), "numbers": IntRange(lo=0)},
)
