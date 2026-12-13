"""Item 114, proportions: the figure's width to height ratio is drawn from [A, B] and the area stays that of the look.
A plot fails (PlotFailed) when its tight box leaves the figure or a legend is taller than its axes (the shared bounds check)."""
from ..mutator import Mutator
from ..params import FloatRange
from ..fitting import MANY_CURVES, check_fits, many_curves


def warn(settings, cfg):
    if settings["ratio"][0] < 1 and many_curves(cfg):
        return [f"ratios down to {settings['ratio'][0]:g} with more than {MANY_CURVES} curves: a tall figure may not "
                "hold the legend, and such plots are skipped (PlotFailed)"]
    return []


def apply(scene, m):
    width, height = scene.spec.figsize
    ratio = m.draw("ratio")
    area = width * height
    scene.spec.figsize = ((area * ratio) ** 0.5, (area / ratio) ** 0.5)
    scene.on("draw_final", check_fits)


MUTATOR = Mutator(
    shared=True, number=114, _stream_id=149, key="proportions", stage="draw", title="Proportions of the plot",
    apply=apply, warn=warn,
    params={"ratio": FloatRange(lo=0, lo_open=True)},
)
