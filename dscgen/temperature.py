"""Physical limits shared by temperature-window and margin mutators."""
from .scene import PlotFailed

COLDEST_C = -273           # a window starts warmer than item 31's lower bound
ABSOLUTE_ZERO_C = -273.15  # the drawn temperature axis never goes below absolute zero
AXIS_MARGIN = 0.05


def check_left_edge(scene, who):
    w = scene.window
    if not w.start > COLDEST_C:
        raise PlotFailed(f"{who}: the window starts at {w.start:g} °C, not warmer than {COLDEST_C} °C "
                         f"(middle {w.mid:g} °C, width {w.width:g} K)")


def check_axis(scene, fig, axes, who):
    """The drawn temperature axis must not reach below 0 K."""
    left = min(axes["main"].get_xlim())
    if left < scene.units.x(ABSOLUTE_ZERO_C):
        raise PlotFailed(f"{who}: the temperature axis starts at {left:g} {scene.units.x_unit}, below 0 K "
                         f"(window from {scene.window.start:g} °C, {scene.window.width:g} K wide)")


def coldest_axis(start, width):
    return start - AXIS_MARGIN * width
