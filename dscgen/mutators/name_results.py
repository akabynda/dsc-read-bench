"""Item 100, name-results: each curve's name, a lone curve's too (named first in one of the core's formats, as item 98
names it, unless another item has), is followed by a number of its curve with its unit: the sample mass, or the peak
temperature or ΔH of one of its peaks drawn at random (the right answers), one kind and one number of decimals for the
plot. The values are drawn at the layout stage; the texts are written when drawing starts (draw_axes),
in the plot's number style as the layout and draw stages left it, before the legend and the names are drawn."""
from .. import streams
from ..mutator import Mutator
from ..params import Choice, IntRange
from ..stages import NAME_FORMATS, curve_names

NUMBERS = ("mass", "peak temperature", "heat")


def name_unnamed(scene):
    """Curves without a name (a lone curve: the core names only several) get one in a format of the core's rule, drawn
    on a stream of item 98's own (its first spawned child), so that every item that names them names them alike. The
    same as item 98's."""
    if all(c.name for c in scene.curves):
        return
    rng = streams.mutator_values(scene.key, 98).spawn(1)[0]
    names = curve_names(NAME_FORMATS[int(rng.integers(len(NAME_FORMATS)))], len(scene.curves))
    for c in scene.curves:
        c.name = c.name or names[c.index]


def rename(c, name):
    """The curve's new name, in its legend label and its line's label too where they show it."""
    c.name = name
    if c.label:
        c.label = name
    if c.line_kw.get("label"):
        c.line_kw["label"] = name


def apply(scene, m):
    name_unnamed(scene)
    number = m.draw("number")
    peaks = {}
    if number != "mass":
        for c in scene.curves:
            candidates = [ev for ev in c.drawn_events if not ev.is_step]
            if candidates:
                peaks[c.index] = candidates[int(m.rng.integers(len(candidates)))]
                m.record("peak", peaks[c.index].index, into=c)
    decimals = m.draw("decimals")

    def text(scene, c):
        if number == "mass":
            return f"m = {scene.number(c.mass_mg, decimals)} mg"
        ev = peaks.get(c.index)
        if ev is None:
            return None
        if number == "heat":
            return f"ΔH = {scene.number(ev.truth['dH'], decimals)} J/g"
        symbol = "Tc" if ev.kind == "crystallization" else "Tm"
        return f"{symbol} = {scene.number(scene.units.x(ev.truth['peak_C']), decimals)} {scene.units.x_unit}"

    def write(scene, fig, axes):
        for c in scene.curves:
            added = text(scene, c)
            if c.name and added:
                rename(c, f"{c.name}, {added}")
    scene.on("draw_axes", write)


MUTATOR = Mutator(
    number=100, key="name-results", stage="layout", title="Numbers in curve names", apply=apply,
    params={"number": Choice(NUMBERS), "decimals": IntRange(lo=0)},
)
