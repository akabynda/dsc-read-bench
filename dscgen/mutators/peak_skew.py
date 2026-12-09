"""Item 11, peak-skew: the top of every drawn peak splits its width at half height into the part recorded first (the
low-temperature side; shapes are in the heating frame) and the rest. The first part becomes a random share α of the
width from [A, B]: each slope is stretched along the temperature to its part, P(c + (T − c)·w₋/(α·w)) before the top c
and P(c + (T − c)·w₊/((1 − α)·w)) after it, where w₋ and w₊ are the parts of the shape P it replaces and w = w₋ + w₊.
The top and the whole width stay; the reach of each side scales as its slope does. A plot whose only event is such a
peak places it as several events are placed, whole inside the window.

w₋ and w₊ of the generator's peak are the exact distances from its top to half height: shapes.unit_peak gives them to
its measuring grid (0.001 of the unit shape), and fall_to refines them as roots of the peak, with shapes.exponnorm_pdf.
Item 12 uses unit_slope and fall_to too."""
import numpy as np

from .. import shapes
from ..mutator import Mutator
from ..params import FloatRange
from ..scene import generator_peak


def unit_slope(skew):
    """P(t): the generator's peak of this skew and width 1 at half height, top 1 at t = 0, at signed distances t (an
    array) from the top: shapes.peak_shape's stretch of its unit shape."""
    if skew == 0:
        a = 4 * np.log(2)  # generator.peak_shape's Gaussian, exp(−0.5 (x/σ)²) with σ = width / (2 √(2 ln 2))
        return lambda t: np.exp(-a * t * t)
    unit = shapes.unit_peak(skew)
    return lambda t: shapes.exponnorm_pdf(unit.top + t * unit.width, skew) / unit.height


def fall_to(f, levels, guess, rtol=1e-13):
    """x ≥ 0 at which each of several functions, decreasing from 1 at x = 0, falls to its level (0 < level < 1), all
    at once: f maps an array of x, one per function, to their values. guess: where to look first; doubled until the
    function is at or below its level. Illinois iterations (regula falsi that halves a stale end), to rtol of x."""
    levels = np.asarray(levels, float)
    lo, g_lo = np.zeros(levels.size), 1 - levels
    hi = np.array(guess, float)
    g_hi = f(hi) - levels
    for _ in range(200):
        above = g_hi > 0
        if not above.any():
            break
        lo[above], g_lo[above], hi[above] = hi[above], g_hi[above], 2 * hi[above]
        g_hi = np.where(above, f(hi) - levels, g_hi)
    else:
        raise ValueError("a slope does not fall to its level")
    x, last = hi.copy(), np.full(levels.size, -1)  # last: which end moved last, 0 the low one, 1 the high one
    for _ in range(100):
        new = np.where(g_hi != g_lo, hi - g_hi * (hi - lo) / np.where(g_hi != g_lo, g_hi - g_lo, 1), (lo + hi) / 2)
        g = f(new) - levels
        done = (np.abs(new - x) <= rtol * np.abs(new)) | (g == 0)
        x = new
        if done.all():
            return x
        up = g > 0  # the root lies above x
        g_lo = np.where(up, g, np.where(last == 1, g_lo / 2, g_lo))
        g_hi = np.where(up, np.where(last == 0, g_hi / 2, g_hi), g)
        lo, hi, last = np.where(up, x, lo), np.where(up, hi, x), np.where(up, 0, 1)
    raise ValueError("the slopes' roots did not converge")


def half_height_parts(skew):
    """(before, after): the exact distances from the top of the generator's peak of this skew to its half height, in
    its widths at half height."""
    if skew == 0:
        return 0.5, 0.5
    unit, P, sides = shapes.unit_peak(skew), unit_slope(skew), np.array([-1.0, 1.0])
    before, after = fall_to(lambda x: P(sides * x), [0.5, 0.5], [unit.before + 0.01, unit.after + 0.01])
    return float(before), float(after)


def apply(scene, m):
    def drawn(scene, curve, ev, j):
        if ev.is_step or not ev.drawn:
            return
        share = m.draw("share", into=ev)
        old, old_reach = ev.shape, ev.reach
        stretch = []  # (before, after) the top, computed once when first needed

        def factors():
            if not stretch:
                if old is generator_peak:
                    before, after = half_height_parts(ev.p["skew"])
                else:  # a reshaped peak: its reach at half its height is the parts of its width
                    before, after = old_reach(scene.window.width, 0.5)
                width = before + after
                stretch.extend((before / (share * width), after / ((1 - share) * width)))
            return stretch

        def new_shape(T, e):
            before, after = factors()
            c = e.center
            return old(c + np.where(T <= c, before, after) * (T - c), e)

        ev.wrap_shape(new_shape, lambda lr: (lr[0] / factors()[0], lr[1] / factors()[1]))
        scene.rules.place_lone_event = True  # a stretched slope may reach past the window's edge
    scene.on("event_drawn", drawn)


MUTATOR = Mutator(
    number=11, key="peak-skew", stage="events", title="Peak skew", apply=apply,
    params={"share": FloatRange(lo=0, hi=1, lo_open=True, hi_open=True)},
)
