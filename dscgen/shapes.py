"""The generator's peak shape, computed faster and to the same floats, and the half-widths of its skewed peaks.

generator.peak_shape measures the unit shape of each skew on a 60000-point grid at every call (its top, its height and
its width at half height). peak_shape here measures it on the same grid points, but only near the top and the two
half-height crossings, which the shape's single maximum allows, keeps the result per skew, and evaluates scipy's
exponnorm pdf by its own formulas without scipy's per-call checks (exponnorm_pdf). The returned floats equal
generator.peak_shape's bit for bit (dscgen/tests/test_shapes.py checks this); unit_peak(skew) gives the measured unit
shape, with the shares of its width before and after the top.
"""
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from scipy import special
from scipy.stats import exponnorm

_X = np.arange(-20, 40, 0.001)  # generator.peak_shape's measuring grid
_STEP = 50                      # coarse pass: every 50th grid point
_WINDOW = 3 * _STEP             # grid points searched on each side of a coarse estimate


def exponnorm_pdf(x, K):
    """scipy.stats.exponnorm.pdf(x, K) for K > 0, to the same floats, without scipy's per-call checks: exp of its log
    pdf, by its two formulas (erfcx where x <= 1/K and K < 1, else the normal log cdf)."""
    x = np.asarray(x, float)
    u = (-x + 1.0 / K) / np.sqrt(2)
    use_erfcx = np.logical_and(u >= 0, K < 1)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        by_erfcx = -np.log(2) - 0.5 * (x ** 2) - np.log(K) + np.log(special.erfcx(u))
        inv = 1.0 / K
        by_cdf = inv * (-x + 0.5 * inv) + special.log_ndtr(x - inv) - np.log(K)
    return np.exp(np.where(use_erfcx, by_erfcx, by_cdf))


def _window(i, n):
    return max(i - _WINDOW, 0), min(i + _WINDOW + 1, n)


def _full_measure(skew):
    y = exponnorm.pdf(_X, K=skew)  # scipy itself, as generator.peak_shape
    above = np.flatnonzero(y >= y.max() / 2)
    return int(np.argmax(y)), float(y.max()), int(above[0]), int(above[-1])


@lru_cache(maxsize=8192)
def measure(skew):
    """(index of the top, height of the top, first and last index at or above half height) of exponnorm with K = skew on
    generator.peak_shape's grid, as that function finds them. Two calls of the pdf: every 50th point, then the grid
    points near the coarse top and the coarse half-height crossings."""
    n = _X.size
    coarse = exponnorm_pdf(_X[::_STEP], skew)
    above_c = np.flatnonzero(coarse >= coarse.max() / 2) * _STEP
    if above_c.size == 0:
        return _full_measure(skew)
    windows = [_window(int(np.argmax(coarse)) * _STEP, n), _window(int(above_c[0]), n), _window(int(above_c[-1]), n)]
    idx = np.concatenate([np.arange(a, b) for a, b in windows])
    y = exponnorm_pdf(_X[idx], skew)
    (a0, b0), (a1, b1), (a2, b2) = windows
    k1, k2 = b0 - a0, b0 - a0 + b1 - a1
    y_top, y_left, y_right = y[:k1], y[k1:k2], y[k2:]
    i_top, y_max = a0 + int(np.argmax(y_top)), float(y_top.max())
    left = a1 + np.flatnonzero(y_left >= y_max / 2)
    right = a2 + np.flatnonzero(y_right >= y_max / 2)
    inside = (a0 < i_top < b0 - 1 and left.size and right.size and (left[0] > a1 or a1 == 0)
              and (right[-1] < b2 - 1 or b2 == n))
    if not inside:  # the top or a crossing is not inside its window: measure everything
        return _full_measure(skew)
    return i_top, y_max, int(left[0]), int(right[-1])


def peak_shape(T, center, fwhm, skew):
    """generator.peak_shape(T, center, fwhm, skew), to the same floats."""
    if skew == 0:
        sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
        return np.exp(-0.5 * ((T - center) / sigma) ** 2)
    i_top, y_max, i_first, i_last = measure(skew)
    unit_fwhm = _X[i_last] - _X[i_first]
    x_top = _X[i_top]
    stretch = fwhm / unit_fwhm
    return exponnorm_pdf((T - center) / stretch + x_top, skew) / y_max


class UnitPeak(NamedTuple):
    """The exponnorm shape of one skew as generator.peak_shape measures it on its grid: top (x of the highest grid
    point), height (the pdf there), width (span of the grid points at or above half of it), and before, after: the
    shares of that width before and after the top."""
    top: float
    height: float
    width: float
    before: float
    after: float


def unit_peak(skew):
    """UnitPeak of a skew > 0: what generator.peak_shape stretches and moves to make a skewed peak."""
    i_top, y_max, i_first, i_last = measure(skew)
    width = float(_X[i_last] - _X[i_first])
    return UnitPeak(float(_X[i_top]), y_max, width, float(_X[i_top] - _X[i_first]) / width,
                    float(_X[i_last] - _X[i_top]) / width)


def half_widths(skew):
    """(left, right): how far a generator peak of this skew reaches before and after its top at half height, as shares
    of its full width at half height (left + right = 1). Gaussian (skew 0): (0.5, 0.5)."""
    if skew == 0:
        return 0.5, 0.5
    i_top, _, i_first, i_last = measure(skew)
    unit_fwhm = _X[i_last] - _X[i_first]
    return float((_X[i_top] - _X[i_first]) / unit_fwhm), float((_X[i_last] - _X[i_top]) / unit_fwhm)


# Reach: how far a shape goes left and right of its center before it is within `level` of its height of its levels
# before and after (gen_events.reach). For the generator's own shapes it is known without measuring the profile.

SKEWS = np.round(np.arange(0.3, 1.0001, 0.01), 2)  # generator.draw_params draws skews of skewed peaks from [0.3, 1]
_UNIT = np.arange(-5, 15, 0.0005)                 # a peak 1 K wide at half height, measured at 0.0005 K
_skew_tables = {}


@lru_cache(maxsize=4096)
def _unit_reach(skew, level):
    """Reach of a generator peak 1 K wide at half height, measured on _UNIT."""
    moving = _UNIT[peak_shape(_UNIT, 0.0, 1.0, skew) > level]
    return float(-moving[0]), float(moving[-1])


def skewed_reach_per_width(skew, level):
    """Reach of a skewed generator peak 1 K wide at half height: linear interpolation in a table over SKEWS, measured
    once per process and level (generator.peak_shape is a stretch of one shape per skew, so the reach scales with the
    width); outside SKEWS measured for that skew."""
    if not SKEWS[0] <= skew <= SKEWS[-1]:
        return _unit_reach(float(skew), level)
    if level not in _skew_tables:
        _skew_tables[level] = np.array([_unit_reach(float(k), level) for k in SKEWS])
    table = _skew_tables[level]
    return float(np.interp(skew, SKEWS, table[:, 0])), float(np.interp(skew, SKEWS, table[:, 1]))


def generator_reach(ev, level):
    """Reach (left, right), K, of an event with the generator's own shape for its current params (event_C, width_K,
    skew): steps and Gaussian peaks in closed form, skewed peaks from skewed_reach_per_width."""
    w, skew = ev.p["width_K"], ev.p.get("skew")
    if ev.is_step:
        half = w / 2 * np.arctanh(1 - 2 * level)  # where 0.5 (1 + tanh(2x / w)) reaches level and 1 - level
        return float(half), float(half)
    if skew == 0:
        half = w / (2 * np.sqrt(2 * np.log(2))) * np.sqrt(2 * np.log(1 / level))  # Gaussian at level
        return float(half), float(half)
    left, right = skewed_reach_per_width(skew, level)
    return left * w, right * w
