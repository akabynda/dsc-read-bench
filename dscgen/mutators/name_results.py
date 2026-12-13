"""Item 69, name-results: each curve's name, a lone curve's too (named first in one of the core's formats, as item 67
names it, unless another item has), is followed by a number of its curve with its unit: the sample mass, or the peak
temperature or ΔH of one of its peaks drawn at random (the right answers), one kind and one number of decimals for the
plot. The values are drawn at the layout stage; the texts are written when drawing starts (draw_axes),
in the plot's number style as the layout and draw stages left it, before the legend and the names are drawn."""
from ..names import name_unnamed
from ..mutator import Mutator
from ..params import Choice, IntRange

NUMBERS = ("mass", "peak temperature", "heat")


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
    number=69, _stream_id=100, key="name-results", stage="layout", title="Numbers in curve names", apply=apply,
    params={"number": Choice(NUMBERS), "decimals": IntRange(lo=0)},
)
