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

BOW_WIDTH_K = 10  # generator.draw_params: the bow drawn with a peak wider than this is scaled by (10 K / width)²
TABLE_ERROR = 2e-3  # bound on relative error of the tabulated foot reach (tests/test_mut_peak_foot_left.py)

_X = np.arange(-20, 40, 0.001)  # generator.peak_shape's measuring grid
_STEP = 50                      # coarse pass: every 50th grid point
_WINDOW = 3 * _STEP             # grid points searched on each side of a coarse estimate


def bow_factor(width_K):
    """The generator's bow factor at a peak's full width at half height in the 100 K frame."""
    return min(1, (BOW_WIDTH_K / width_K) ** 2)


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


def unit_slope(skew):
    """P(t): the generator's peak of this skew and width 1 at half height, top 1 at t = 0, at signed distances t (an
    array) from the top: shapes.peak_shape's stretch of its unit shape."""
    if skew == 0:
        a = 4 * np.log(2)  # generator.peak_shape's Gaussian, exp(−0.5 (x/σ)²) with σ = width / (2 √(2 ln 2))
        return lambda t: np.exp(-a * t * t)
    unit = unit_peak(skew)
    return lambda t: exponnorm_pdf(unit.top + t * unit.width, skew) / unit.height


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
    unit, P, sides = unit_peak(skew), unit_slope(skew), np.array([-1.0, 1.0])
    before, after = fall_to(lambda x: P(sides * x), [0.5, 0.5], [unit.before + 0.01, unit.after + 0.01])
    return float(before), float(after)


_SLOPE_SIDES = np.array([-1.0, 1.0])


class Slopes:
    """Both slopes of a peak: the old ones P(∓x), P a function of signed distances from the top in some unit, each
    mixed with itself stretched k times with the share u, then squeezed back to its old reach at half height. half: a
    first guess of the old slopes' half-height distance in that unit; level: the first level whose reach is found."""

    def __init__(self, P, u, k, half, level):
        self.P, self.u, self.k = P, np.asarray(u, float), np.asarray(k, float)
        # at once, before and after the top: x1 of the old slopes and x2 of the mixed ones at 1/2, the mixed at `level`
        sides, u6, k6 = np.repeat(_SLOPE_SIDES, 3), np.repeat(self.u, 3) * np.tile([0, 1, 1], 2), np.repeat(self.k, 3)
        levels = np.tile([0.5, 0.5, level], 2)
        x = fall_to(lambda x: self.mixed(x, sides, u6, k6), levels, half * np.tile([1, 1, 2.5], 2) * k6)
        self.x1 = x[[0, 3]]
        self.squeeze = x[[1, 4]] / self.x1
        self.reaches = {0.5: self.x1, level: x[[2, 5]] / self.squeeze}

    def mixed(self, x, sides, u, k):
        """(1 − u)·P(s·x) + u·P(s·x/k), with one call of P."""
        y = self.P(np.concatenate([sides * x, sides * x / k]))
        return (1 - u) * y[:x.size] + u * y[x.size:]

    def reach(self, level):
        """(before, after): how far the new slopes reach before they fall to `level` (0 < level < 1)."""
        if level not in self.reaches:
            if not 0 < level < 1:
                raise ValueError(f"a peak's reach is measured at a level between 0 and 1, not {level}")
            x = fall_to(lambda x: self.mixed(x, _SLOPE_SIDES, self.u, self.k), [level, level], self.x1 * self.k)
            self.reaches[level] = x / self.squeeze
        return self.reaches[level]


def exact_foot_reach(skew, side, u, k, level):
    """The reach at `level` of one new slope (side −1 before the top, +1 after) of a generator peak of this skew, in
    its widths at half height, for arrays u and k: roots, all at once."""
    P, x1 = unit_slope(skew), half_height_parts(skew)[0 if side < 0 else 1]
    u, k = np.asarray(u, float).ravel(), np.asarray(k, float).ravel()
    uu, kk = np.tile(u, 2), np.tile(k, 2)
    levels = np.repeat([0.5, level], u.size)  # x2 of each slope, then its reach before the squeeze
    x = fall_to(lambda x: (1 - uu) * P(side * x) + uu * P(side * x / kk), levels,
                x1 * kk * np.repeat([1.0, 2.5], u.size))
    return x[u.size:] * x1 / x[:u.size]


def foot_reach(share, stretch, level):
    """Both sides' reach at `level` of a Gaussian generator peak with feet (u, k), in its widths: exact."""
    return 2 * float(exact_foot_reach(0.0, 1, [share], [stretch], level)[0])
