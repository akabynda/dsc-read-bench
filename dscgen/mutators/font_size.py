"""Item 110, font-size: the size of the letters, in points, drawn from [A, B] separately for the axis labels, the tick
numbers, the curve names, the title and the other texts (event texts, corner texts, other). Set on the text groups before
anything is measured; the title also through spec.title_kw, which its wrapping measures with. A plot fails (PlotFailed)
when, after tight_layout, the figure's tight box leaves the figure or a legend is taller than its axes: large letters with
many curves."""
from matplotlib.text import Text

from ..event_texts import strip_room
from ..feasible import boundary, draw_from
from ..mutator import Mutator
from ..params import FloatRange
from ..fitting import MANY_CURVES, check_fits, many_curves

KINDS = (("axis labels",), ("tick numbers",), ("curve names",), ("title",), ("event texts", "corner texts", "other"))


def warn(settings, cfg):
    if settings["size"][1] > 12 and many_curves(cfg):
        return [f"sizes up to {settings['size'][1]:g} pt with more than {MANY_CURVES} curves: the legend may not fit, "
                "and such plots are skipped (PlotFailed)"]
    return []


def strip_size(scene, m, fig):
    """Reserve one line at the selected events. All panels use the same height and the tightest strip."""
    low, high = m.settings["size"]
    first = scene.panels[0]
    height = first.axes["main"].bbox.height * 72 / fig.dpi
    available = min(strip_room(panel, height) for panel in scene.panels)
    if available == float("inf") or low == high:
        return m.draw("size")
    sample = Text(text="lp", **first.texts.styles["event texts"])  # matplotlib's single-line font metrics
    sample.set_figure(fig)
    cap = high
    old = fig.dpi
    try:
        for dpi in dict.fromkeys((old, first.spec.dpi)):
            fig.set_dpi(dpi)
            renderer = fig.canvas.get_renderer()

            def fits(size):
                sample.set_fontsize(size)
                return sample.get_window_extent(renderer).height * 72 / dpi <= available

            if not fits(cap):
                # The provisional strip can still grow at tight_layout. Verify even the minimum on the final axes.
                cap = boundary(low, cap, fits) if fits(low) else low
    finally:
        fig.set_dpi(old)
    allowed = scene.rules.constrain("font-size", "size", (low, high), (low, cap),
                                    "reserve one text line at the tightest selected strip event",
                                    groups=list(KINDS[-1]), room_pt=float(available))
    return draw_from(m, "size", allowed)


def apply(scene, m):
    for groups in KINDS[:-1]:
        size = m.draw("size")
        for group in groups:
            scene.texts.style(group, fontsize=size)
        if groups == ("title",):
            scene.spec.title_kw["fontsize"] = size

    def others(scene, fig, axes):
        size = strip_size(scene, m, fig)
        for group in KINDS[-1]:
            scene.texts.style(group, fontsize=size)
    scene.on("draw_axes", others)
    scene.on("draw_final", check_fits)


MUTATOR = Mutator(
    shared=True, number=110, _stream_id=145, key="font-size", stage="draw", title="Font size", apply=apply, warn=warn,
    params={"size": FloatRange(lo=0, lo_open=True)},
)
