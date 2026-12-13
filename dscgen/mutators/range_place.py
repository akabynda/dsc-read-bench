"""Item 24, range-place: the middle of the temperature window is `middle` °C, from [A, B], instead of the base event's
place ± 10 K. The window keeps its width, which item 23 may set before. A lone event keeps its place relative to the
middle, as the core moves it; several events are placed in the window. The window's left edge must be warmer than
−273 °C: A > −273 is checked on loading, and a plot fails when its window starts at or below −273 °C with its drawn
middle and width, or when its drawn temperature axis reaches below 0 K."""
from .._bench import generator
from ..feasible import bounded
from ..mutator import Mutator
from ..params import FloatRange
from ..temperature import (ABSOLUTE_ZERO_C, COLDEST_C, check_axis, check_left_edge, coldest_axis,
                           minimum_margin, window_issue)


def apply(scene, m):
    width, margin = scene.window.width, minimum_margin(scene)
    reason = (window_issue(m.settings["middle"][1], width, margin)
              or "Keep the rounded window and the minimum axis margin above absolute zero")
    scene.window.mid = bounded(scene, m, "middle", lambda x: not window_issue(x, width, margin), reason,
                               lower=True, width_K=width)
    scene.on("events_placed", lambda scene: check_left_edge(scene, "range-place"))
    scene.on("draw_final", lambda scene, fig, axes: check_axis(scene, fig, axes, "range-place"))


def warn(settings, cfg):
    """A middle from A with the widest window the config allows puts the left edge at or below −273 °C or the axis
    below 0 K."""
    width = cfg.mutators.get("range-width")
    widths = [generator.WINDOW_K]
    if width and width["on"]:
        widths = [width["width"][1]] + ([] if width["p"] == 1 else [generator.WINDOW_K])
    a, widest = settings["middle"][0], max(widths)
    start = round(a - widest / 2, 1)
    if start <= COLDEST_C or coldest_axis(start, widest) < ABSOLUTE_ZERO_C:
        return [f"middle from {a:g} °C with windows up to {widest:g} K wide: a window may start at {start:g} °C and "
                f"its axis at {coldest_axis(start, widest):g} °C; plots whose window starts at or below {COLDEST_C} °C "
                f"or whose axis reaches below 0 K fail"]
    return []


MUTATOR = Mutator(
    number=24, _stream_id=31, key="range-place", stage="events", title="Middle of the temperature window",
    apply=apply, warn=warn,
    params={"middle": FloatRange(lo=COLDEST_C, lo_open=True,
                                 note="the window's left edge warmer than -273 °C, checked on each plot")},
)
