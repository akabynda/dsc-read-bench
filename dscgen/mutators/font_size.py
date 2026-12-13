"""Item 110, font-size: the size of the letters, in points, drawn from [A, B] separately for the axis labels, the tick
numbers, the curve names, the title and the other texts (event texts, corner texts, other). Set on the text groups before
anything is measured; the title also through spec.title_kw, which its wrapping measures with. A plot fails (PlotFailed)
when, after tight_layout, the figure's tight box leaves the figure or a legend is taller than its axes: large letters with
many curves."""
from ..mutator import Mutator
from ..params import FloatRange
from ..fitting import MANY_CURVES, check_fits, many_curves

KINDS = (("axis labels",), ("tick numbers",), ("curve names",), ("title",), ("event texts", "corner texts", "other"))


def warn(settings, cfg):
    if settings["size"][1] > 12 and many_curves(cfg):
        return [f"sizes up to {settings['size'][1]:g} pt with more than {MANY_CURVES} curves: the legend may not fit, "
                "and such plots are skipped (PlotFailed)"]
    return []


def apply(scene, m):
    for groups in KINDS:
        size = m.draw("size")
        for group in groups:
            scene.texts.style(group, fontsize=size)
        if groups == ("title",):
            scene.spec.title_kw["fontsize"] = size
    scene.on("draw_final", check_fits)


MUTATOR = Mutator(
    shared=True, number=110, _stream_id=145, key="font-size", stage="draw", title="Font size", apply=apply, warn=warn,
    params={"size": FloatRange(lo=0, lo_open=True)},
)
