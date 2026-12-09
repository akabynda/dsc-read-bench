"""Item 145, font-size: the size of the letters, in points, drawn from [A, B] separately for the axis labels, the tick
numbers, the curve names, the title and the other texts (event texts, corner texts, other). Set on the text groups before
anything is measured; the title also through spec.title_kw, which its wrapping measures with. A plot fails (PlotFailed)
when, after tight_layout, the figure's tight box leaves the figure or a legend is taller than its axes: large letters with
many curves."""
from ..mutator import Mutator
from ..params import FloatRange
from ..scene import PlotFailed

KINDS = (("axis labels",), ("tick numbers",), ("curve names",), ("title",), ("event texts", "corner texts", "other"))
INCHES = 0.02  # tolerance of the figure's edge, 3 px at 150 dpi
MANY_CURVES = 8


def check_fits(scene, fig, axes):
    """PlotFailed when the figure's tight box leaves the figure, or a legend is taller than its axes (drawn over the
    title or beyond the figure)."""
    renderer = fig.canvas.get_renderer()
    box, (width, height) = fig.get_tightbbox(renderer), fig.get_size_inches()
    if box.x0 < -INCHES or box.y0 < -INCHES or box.x1 > width + INCHES or box.y1 > height + INCHES:
        raise PlotFailed(f"the drawing leaves the figure: tight box {box.x0:.2f}, {box.y0:.2f} to {box.x1:.2f}, "
                         f"{box.y1:.2f} in a figure of {width:.2f} x {height:.2f} in")
    for name, ax in axes.items():
        legend = ax.get_legend()
        if legend is not None and legend.get_window_extent(renderer).height > ax.get_window_extent(renderer).height:
            raise PlotFailed(f"the legend of axes {name!r} is taller than the axes")


def many_curves(cfg):
    section = cfg.mutators.get("curve-count")
    return section is not None and section["on"] and section["count"][1] > MANY_CURVES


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
    shared=True, number=145, key="font-size", stage="draw", title="Font size", apply=apply, warn=warn,
    params={"size": FloatRange(lo=0, lo_open=True)},
)
