"""The extent of a step and an added Gaussian bell, shared with width checks."""
import math

import numpy as np
from scipy.optimize import brentq

from .scene import Event, generator_step

KEY = "step-overshoot"
NAMES = ("height", "place", "width")
SIGMA_PER_FWHM = 1 / (2 * math.sqrt(2 * math.log(2)))


def drawn_values(ev):
    """(ϱ, θ₁, θ₂) drawn for this step, or None."""
    values = ev.info.get(KEY)
    return None if values is None else tuple(values[name][-1] for name in NAMES)


def reach_with_bell(ev, step, step_reach, level, span):
    """(before, after): how far before and after its midpoint the step (shape `step`, 0 to 1, and its own reach
    `step_reach`) with its bell is off its levels by more than `level` of its height, the step's height being 1:
    - before the midpoint the off is S + ϱG, which falls as the distance grows: a root, by brentq;
    - after it the off is |ϱG − (1 − S)|, the bell partly filling what the step still lacks, which may cross the level
      several times: the last crossing, before the step's own reach and the bell's at the level, is found on samples
      w/200 apart (σ/40 over the bell when it is narrower than w/10) and refined by brentq.
    One float at a time on the generator's step (about 0.1 ms in all), on the step's own shape if it is reshaped."""
    height, place, width = drawn_values(ev)
    c, w = ev.center, ev.p["width_K"]
    top, sigma = place * w, width * w * SIGMA_PER_FWHM
    if step is generator_step:
        def S(x):
            return 0.5 * (1 + math.tanh(2 * x / w))

        def S_all(x):
            return 0.5 * (1 + np.tanh(2 * x / w))
    else:
        def S(x):
            return float(step(np.array([c + x]), ev)[0])

        def S_all(x):
            return step(c + x, ev)

    def G(x):
        return height * math.exp(-0.5 * ((x - top) / sigma) ** 2)

    before = fall_from(lambda x: S(-x) + G(-x), 0.0, level, w)
    # after the midpoint: nothing is off beyond the step's own reach and the bell's at the level
    far = max(step_reach(span, level)[1], top + sigma * math.sqrt(2 * math.log(height / level)) if height > level
              else top)
    x = np.linspace(0.0, far, max(int(far / w * 200), 50) + 1)
    if sigma < w / 10:
        x = np.union1d(x, np.linspace(max(top - 8 * sigma, 0.0), min(top + 8 * sigma, far), 641))
    off = np.abs(height * np.exp(-0.5 * ((x - top) / sigma) ** 2) - (1 - S_all(x)))
    i = np.flatnonzero(off > level)
    if i.size == 0:
        return before, 0.0
    i = i[-1]
    if i == x.size - 1:
        return before, float(x[-1])
    def excess(t):
        return abs(G(t) - (1 - S(t))) - level
    if excess(x[i + 1]) >= 0:  # the samples' and the floats' rounding disagree at the sample after the crossing
        return before, float(x[i + 1])
    return before, float(brentq(excess, x[i], x[i + 1]))


def fall_from(f, start, level, scale):
    """The x > start at which f, above `level` at start and falling after it, falls to the level."""
    if f(start) <= level:
        raise ValueError(f"a step's reach is measured at a level below 1/2, not {level}")
    hi = start + scale
    while f(hi) > level:
        start, hi = hi, hi + 2 * (hi - start)
    return float(brentq(lambda x: f(x) - level, start, hi))


def lone_reach(height, place, width, level):
    """Both sides' reach at `level` of a step of width 1 with a bell (ϱ, θ₁, θ₂), in its widths."""
    ev = Event({"event": "glass_transition", "event_C": 0.0, "width_K": 1.0, "skew": None, "height": 1.0})
    ev.info[KEY] = {"height": [height], "place": [place], "width": [width]}
    return sum(reach_with_bell(ev, ev.shape, ev.reach, level, 100.0))
