"""Item 23, range-width: the temperature window is `width` K wide instead of 100 K, and every base length in K scales
with it by s = width / 100 (decisions.md, point 14): the width of each event, the ±10 K offset of the window's middle
from the base event, the 5 K margin, and the 0.1 K recording step, so a curve keeps 1001 recorded points. Event
lengths are taken as drawn in the 100 K frame and scaled when each event is drawn. The generator's bow rule,
bow × min(1, (10 K / width)²) for peaks, scaled means 10 K × s against width × s: the factor and so the bow drawn stay.
A lone event is placed as several are (rules.place_lone_event), whole inside the window. The truth grid stays 0.01 K.

A plot fails (PlotFailed) when its window starts at or below −273 °C, when its drawn temperature axis reaches below
0 K, or when the window is too narrow for the right answers: grids of fewer than two distinct points, or, below 10 K,
right answers the generator's constructions reject on the 0.01 K grid."""
import math
from copy import deepcopy

import numpy as np

from .._bench import generator
from ..feasible import bounded, draw_from
from ..mutator import Mutator
from ..params import FloatRange
from ..scene import FINE_STEP, PlotFailed
from ..stages import truth_of
from ..temperature import (ABSOLUTE_ZERO_C, COLDEST_C, check_axis, check_left_edge, coldest_axis,
                           minimum_margin, window_issue)

EVENT_MIN_C = 60           # generator.draw_params: the base event at 60-300 °C, the window's middle within 10 K of it
OFFSET_K = 10
NARROWEST_K = 2            # generator.draw_params: the narrowest peak, FWHM at 100 K
MIN_TRUTH_POINTS = 20      # truth-grid points across the narrowest event below which right answers get coarse
NARROW_K = MIN_TRUTH_POINTS * FINE_STEP * generator.WINDOW_K / NARROWEST_K  # 10 K: windows checked for degenerate truths


def scale_event(p, s):
    """Scale an event's lengths drawn in the 100 K frame by s: its width and the offset of the window's middle."""
    p["width_K"] *= s
    p["window_mid_C"] = p["event_C"] + s * (p["window_mid_C"] - p["event_C"])


def check_narrow(scene):
    """Grids of fewer than two distinct points, and below NARROW_K the generator's constructions on the truth grid,
    fail the plot instead of stopping the run."""
    w = scene.window
    T, fine = w.grid(), w.fine()
    if T.size < 2 or not np.all(np.diff(T) > 0) or fine.size < 2:
        raise PlotFailed(f"range-width: a {w.width:g} K window gives {T.size} recorded and {fine.size} truth-grid "
                         f"points, not two distinct ones")
    if w.width < NARROW_K:
        for c in scene.curves:
            for ev in c.drawn_events:
                try:
                    truth_of(ev, fine, c.rate_K_per_min, c.direction)
                except AssertionError as e:
                    raise PlotFailed(f"range-width: in a {w.width:g} K window the right answers of curve {c.index}, "
                                     f"event {ev.index} cannot be taken on the {FINE_STEP:g} K grid: {e}") from None


def draw_width(scene, m):
    margin = minimum_margin(scene)
    place = scene.runs.get("range-place")
    low, high = m.settings["width"]
    if high <= FINE_STEP / 2:
        raise PlotFailed(f"range-width: at most {high:g} K gives fewer than two truth-grid points")
    # Window.fine uses round(width / FINE_STEP) + 1 and round(0.5) is zero.
    limits = scene.rules.constrain("range-width", "width", (low, high),
                                   (math.nextafter(FINE_STEP / 2, math.inf), math.inf),
                                   "Keep two distinct truth-grid points")
    if place and place.applied:
        center, offset = place.settings["middle"][1], 0
    elif not window_issue(EVENT_MIN_C - high / generator.WINDOW_K * OFFSET_K, high, margin):
        return draw_from(m, "width", limits)
    else:
        # The core draws this event after the mutators. Its real stream still owns that draw and the noise.
        c = scene.curves[0]
        p = generator.draw_params(c.noise, c.baseline, scene.knobs["event"], deepcopy(scene.base_rng))
        center, offset = p["event_C"], p["window_mid_C"] - p["event_C"]

    def issue(width):
        return window_issue(center + width / generator.WINDOW_K * offset, width, margin)

    return bounded(scene, m, "width", lambda width: not issue(width),
                   issue(limits[0]) or "Keep the rounded window and the minimum axis margin above absolute zero",
                   requested=limits)


def apply(scene, m):
    width = draw_width(scene, m)
    s = width / generator.WINDOW_K
    scene.window.width = width
    scene.window.step *= s
    scene.rules.set("range-width", "margin_K", scene.rules.margin_K * s)
    scene.rules.set("range-width", "place_lone_event", True)
    scene.on("event_drawn", lambda scene, curve, ev, j: scale_event(ev.p, s))
    scene.on("events_placed", lambda scene: check_left_edge(scene, "range-width"))
    scene.on("events_placed", check_narrow)
    scene.on("draw_final", lambda scene, fig, axes: check_axis(scene, fig, axes, "range-width"))


def warn(settings, cfg):
    """Widths at which the base window middle puts some windows' left edge at or below −273 °C or their axis below
    0 K, and windows too narrow for the truth grid."""
    a, b = settings["width"]
    out = []
    place = cfg.mutators.get("range-place")
    if not (place and place["on"] and place["p"] == 1):  # else the middle is range-place's, which warns about it
        start = EVENT_MIN_C - OFFSET_K * b / generator.WINDOW_K - b / 2
        if start <= COLDEST_C or coldest_axis(start, b) < ABSOLUTE_ZERO_C:
            out.append(f"width up to {b:g} K: with the base window middle a window may start at {start:g} °C and its "
                       f"axis at {coldest_axis(start, b):g} °C; plots whose window starts at or below {COLDEST_C} °C "
                       f"or whose axis reaches below 0 K fail")
    if a < NARROW_K:
        out.append(f"width from {a:g} K: the narrowest events ({NARROWEST_K:g} K × {a:g} / 100) span fewer than "
                   f"{MIN_TRUTH_POINTS} points of the {FINE_STEP:g} K truth grid; their right answers are coarse, "
                   f"and plots whose right answers cannot be taken fail")
    return out


MUTATOR = Mutator(
    number=23, _stream_id=30, key="range-width", stage="events", title="Width of the temperature window",
    apply=apply, warn=warn,
    params={"width": FloatRange(lo=0, lo_open=True)},
)
