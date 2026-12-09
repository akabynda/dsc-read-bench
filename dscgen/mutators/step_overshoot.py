"""Item 14, step-overshoot: on curves recorded on heating, a bell is added to every drawn step, in the step's direction,
as on aged glass: s(T) = h·[S(T; c, w) + ϱ·G(T; c + θ₁·w, θ₂·w)], where S is the step of midpoint c, width w and height
h, and G the generator's Gaussian peak of height 1, top c + θ₁·w and width θ₂·w at half height. ϱ, θ₁ and θ₂ are drawn
for each step when it is drawn; the bell is a part of the curve, not of the event, so the step's right answers are its
own. Placement counts the bell: the step's reach is extended over it, and a plot whose only event is such a step places
it as several events are placed, whole inside the window. The bell joins the baseline parts of the curve itself when
the curve is prepared; branches added by curve.add_branch (a return loop) get none, heating or cooling, since reheating
after cooling through Tg erases the ageing that makes the overshoot."""
import math

import numpy as np
from scipy.optimize import brentq

from .. import shapes
from ..mutator import Mutator
from ..params import FloatRange
from ..scene import Event, generator_step

KEY = "step-overshoot"
NAMES = ("height", "place", "width")
TAG = "step_overshoot_of"  # attribute of a bell (a baseline part): the step it belongs to
SIGMA_PER_FWHM = 1 / (2 * math.sqrt(2 * math.log(2)))


def drawn_values(ev):
    """(ϱ, θ₁, θ₂) drawn for this step, or None."""
    values = ev.info.get(KEY)
    return None if values is None else tuple(values[name][-1] for name in NAMES)


def bell(ev):
    """The bell on step ev, W/g, a function of T tagged with its step; read from the step when the curve is computed."""
    height, place, width = drawn_values(ev)

    def part(T):
        w = ev.p["width_K"]
        return (ev.sign * ev.height * height) * shapes.peak_shape(T, ev.center + place * w, width * w, 0.0)
    setattr(part, TAG, ev)
    return part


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


def add_bells(scene, line):
    """The bells of the curve's own steps; a branch (line.branch > 0) gets none, and loses those it copied from its
    curve's baseline parts."""
    want = [ev for ev in line.drawn_events if drawn_values(ev) is not None] if line.branch == 0 else []
    parts = [p for p in line.baseline_parts if getattr(p, TAG, None) is None or getattr(p, TAG) in want]
    have = [getattr(p, TAG) for p in parts if getattr(p, TAG, None) is not None]
    line.baseline_parts = parts + [bell(ev) for ev in want if ev not in have]


def apply(scene, m):
    def drawn(scene, curve, ev, j):
        if not ev.is_step or not ev.drawn or curve.direction != "heating":
            return
        for name in NAMES:
            m.draw(name, into=ev)
        step, step_reach = ev.shape, ev.reach
        ev.reach = lambda span, level: reach_with_bell(ev, step, step_reach, level, span)  # placement counts the bell
        scene.rules.place_lone_event = True
    scene.on("event_drawn", drawn)
    scene.on("curve_prepared", add_bells)


def lone_reach(height, place, width, level):
    """Both sides' reach at `level` of a step of width 1 with a bell (ϱ, θ₁, θ₂), in its widths."""
    ev = Event({"event": "glass_transition", "event_C": 0.0, "width_K": 1.0, "skew": None, "height": 1.0})
    ev.info[KEY] = {"height": [height], "place": [place], "width": [width]}
    return sum(reach_with_bell(ev, ev.shape, ev.reach, level, 100.0))


MUTATOR = Mutator(
    number=14, key=KEY, stage="events", title="Overshoot on a step", apply=apply,
    params={"height": FloatRange(lo=0, lo_open=True), "place": FloatRange(lo=0.5, hi=1.5),
            "width": FloatRange(lo=0, hi=2, lo_open=True)},
)
