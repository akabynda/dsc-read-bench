"""Item 52, x-margin: the temperature axis reaches beyond each edge of the temperature window by a share of the window's
width, drawn from [A, B] for the left side and for the right side (0.05 each in the base, matplotlib's margin). The
limits are set from the window, not from the drawn data, so curves that end inside the window (item 25) or a grid
that stops short of its right edge (item 21) keep them; set at the draw stage, in spec.limits["x"].

No plot may show temperatures below absolute zero (decisions.md point 19): a plot whose drawn temperature axis starts
below 0 K fails with PlotFailed at draw_final, and warn() names margins with which a cold window can reach there."""
from .._bench import generator
from ..feasible import bounded
from ..mutator import Mutator
from ..params import FloatRange
from ..temperature import ABSOLUTE_ZERO_C, check_axis

EVENT_MIN_C = 60  # generator.draw_params: the base event at 60-300 °C, the window's middle within 10 K of it
OFFSET_K = 10     # (item 23 scales the 10 K with the window's width)


def window_limits(window, units, left, right):
    """(low, high) of the temperature axis, plot units: the window's edges with `left` and `right` times its width
    added outside."""
    start, end = units.x(window.start), units.x(window.start + window.width)
    return start - left * window.width, end + right * window.width


def apply(scene, m):
    lim = scene.spec.limits["x"]
    w, x = scene.window, scene.units.x

    def cold_margin():
        return bounded(scene, m, "margin", lambda a: x(w.start) - a * w.width >= x(ABSOLUTE_ZERO_C),
                       "A larger cold-side margin takes the temperature axis below 0 K",
                       side="right" if lim.inverted else "left")

    if lim.inverted:
        hot, cold = m.draw("margin"), cold_margin()
    else:
        cold, hot = cold_margin(), m.draw("margin")
    low, high = window_limits(scene.window, scene.units, cold, hot)
    lim.limits = (low, high)
    scene.on("draw_final", lambda scene, fig, axes: check_axis(scene, fig, axes, "x-margin"))


def coldest_axis(settings, cfg):
    """The coldest start of the temperature axis, °C, the config allows: the widest window (item 23's B, else 100 K)
    at the coldest middle (item 24's A, else the base event's lowest place less its offset), less B times its width."""
    widths = [generator.WINDOW_K]
    width = cfg.mutators.get("range-width")
    if width and width["on"]:
        widths = [width["width"][1]] + ([] if width["p"] == 1 else widths)
    widest = max(widths)
    middles = [EVENT_MIN_C - OFFSET_K * widest / generator.WINDOW_K]
    place = cfg.mutators.get("range-place")
    if place and place["on"]:
        middles = [place["middle"][0]] + ([] if place["p"] == 1 else middles)
    return min(middles) - widest / 2 - settings["margin"][1] * widest


def warn(settings, cfg):
    low = coldest_axis(settings, cfg)
    if low < ABSOLUTE_ZERO_C:
        return [f"margin up to {settings['margin'][1]:g} of the window's width: a temperature axis may start at "
                f"{low:g} °C, below 0 K; such plots fail"]
    return []


MUTATOR = Mutator(
    number=52, _stream_id=77, key="x-margin", stage="draw", title="Margins left and right of the curves",
    apply=apply, warn=warn,
    params={"margin": FloatRange(lo=0)},
)
