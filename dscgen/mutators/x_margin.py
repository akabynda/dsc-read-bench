"""Item 77, x-margin: the temperature axis reaches beyond each edge of the temperature window by a share of the window's
width, drawn from [A, B] for the left side and for the right side (0.05 each in the base, matplotlib's margin). The
limits are set from the window, not from the drawn data, so curves that end inside the window (item 32) or a grid
that stops short of its right edge (item 27) keep them; set at the draw stage, in spec.limits["x"].

No plot may show temperatures below absolute zero (decisions.md point 19): a plot whose drawn temperature axis starts
below 0 K fails with PlotFailed at draw_final, and warn() names margins with which a cold window can reach there."""
from .._bench import generator
from ..mutator import Mutator
from ..params import FloatRange
from ..scene import PlotFailed

ABSOLUTE_ZERO_C = -273.15
EVENT_MIN_C = 60  # generator.draw_params: the base event at 60-300 °C, the window's middle within 10 K of it
OFFSET_K = 10     # (item 30 scales the 10 K with the window's width)


def window_limits(window, units, left, right):
    """(low, high) of the temperature axis, plot units: the window's edges with `left` and `right` times its width
    added outside."""
    start, end = units.x(window.start), units.x(window.start + window.width)
    return start - left * window.width, end + right * window.width


def check_axis(scene, fig, axes):
    """The drawn temperature axis must not start below 0 K."""
    low = min(axes["main"].get_xlim())
    if low < scene.units.x(ABSOLUTE_ZERO_C):
        raise PlotFailed(f"x-margin: the temperature axis starts at {low:g} {scene.units.x_unit}, below 0 K (window "
                         f"from {scene.window.start:g} °C, {scene.window.width:g} K wide)")


def apply(scene, m):
    left, right = m.draw("margin"), m.draw("margin")
    lim = scene.spec.limits["x"]
    low, high = window_limits(scene.window, scene.units, *((right, left) if lim.inverted else (left, right)))
    lim.limits = (low, high)
    scene.on("draw_final", check_axis)


def coldest_axis(settings, cfg):
    """The coldest start of the temperature axis, °C, the config allows: the widest window (item 30's B, else 100 K)
    at the coldest middle (item 31's A, else the base event's lowest place less its offset), less B times its width."""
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
    number=77, key="x-margin", stage="draw", title="Margins left and right of the curves", apply=apply, warn=warn,
    params={"margin": FloatRange(lo=0)},
)
