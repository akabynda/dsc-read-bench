"""Physical limits shared by temperature-window and margin mutators."""
from .scene import PlotFailed

COLDEST_C = -273           # a window starts warmer than item 24's lower bound
ABSOLUTE_ZERO_C = -273.15  # the drawn temperature axis never goes below absolute zero
AXIS_MARGIN = 0.05


def minimum_margin(scene):
    """The coldest side's minimum extension, in window widths, known at the events stage."""
    margins = scene.runs.get("x-margin")
    if margins and margins.applied:
        return margins.settings["margin"][0]
    step = scene.runs.get("record-step")
    # A custom recording can stop short of the window. Autoscaling then needs its actual endpoints.
    return None if step and step.applied else AXIS_MARGIN


def window_issue(middle, width, margin):
    """Use the same rounded left edge as Window.start, and only the known axis extension."""
    start = round(middle - width / 2, 1)
    if start <= COLDEST_C:
        return f"the window starts at {start:g} °C, not warmer than {COLDEST_C} °C"
    if margin is not None and start - margin * width < ABSOLUTE_ZERO_C:
        return f"the temperature axis starts at {start - margin * width:g} °C, below 0 K"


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
