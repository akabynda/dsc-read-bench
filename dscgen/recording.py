"""Fit the 2% event spans to a uniform recording anchored at the start of the scan."""
import math
from copy import deepcopy

import numpy as np

from .feasible import boundary
from .scene import PlotFailed

KEY = "record-step"
MAX_POINTS = 100_000


def intervals(width, spacing):
    """Keep record_grid's endpoint tolerance in the prediction as well."""
    return width / spacing * (1 + 1e-12) if spacing > 0 else math.inf


def available_room(scene, width, margin, narrow):
    """Upper bound before the step draw. The recording starts at the scan edge, not at the first margin.
    For h in [a,b] the largest k*h ≤ W is min(W, floor(W/a)*b), attained at b or W/k."""
    room = width - 2 * margin
    run = scene.runs.get(KEY)
    if not run or not run.applied:
        return room
    low, high = run.settings["step"]
    k = math.floor(min(MAX_POINTS - 1, intervals(width, low * narrow[0])))
    return min(room, k * (high * narrow[1]) - margin)


def width_bands(requested, steps, margin, span):
    """Widths in fractions of the window for one bare step. With k intervals of size s·x,
    margin + span·x ≤ k·s·x ≤ 1 and span·x ≤ 1 − 2·margin. Eliminate s within its limits."""
    low, high = requested
    a, b = steps
    if high * span <= 1 - 2 * margin and high * (span + b) <= 1 - margin and low * a > 1 / MAX_POINTS:
        return [requested]  # even losing one full interval cannot truncate this step
    bands = []
    for k in range(math.floor(min(MAX_POINTS - 1, intervals(1, low * a))), 0, -1):
        extra = k * b - span
        if extra < 0 or (extra == 0 and margin > 0):
            break
        left = max(low, margin / extra if margin else 0)
        if left > high:
            break
        right = min(high, 1 / (k * a), (1 - 2 * margin) / span)
        if left > right:
            continue
        if bands and left <= bands[-1][1]:
            bands[-1] = (bands[-1][0], right)
        else:
            bands.append((left, right))
    return bands


def step_limits(width, narrow, requested, max_points):
    a, b = requested

    def fits(x):
        return intervals(width, x * narrow) < max_points

    if not fits(b):
        raise PlotFailed(f"record-step: even step {b:g} of {narrow:g} K exceeds {max_points} points in {width:g} K")
    return (a if fits(a) else boundary(b, a, fits)), b


def covering_step(width, narrow, limits, share, needed, index):
    """Keep fitting draws. Redistribute a rejected interval's uniform quantile over the feasible union.
    For k complete steps, needed ≤ k * share * narrow ≤ width. Merge overlapping intervals."""
    low, high = limits
    bands = []
    for k in range(math.floor(intervals(width, low * narrow)), 0, -1):
        a = max(low, needed / (k * narrow))
        if a > high:
            break
        b = min(high, width / (k * narrow))
        if a > b:
            continue
        if bands and a <= bands[-1][1]:
            bands[-1] = (bands[-1][0], b)
        else:
            bands.append((a, b))
    if not bands:
        raise PlotFailed(f"record-step: curve {index} needs {needed:g} K of recorded span in {width:g} K, "
                         f"no whole number of steps of {limits} times {narrow:g} K can cover it")
    return select_band(limits, share, bands)


def select_band(limits, share, bands):
    """Keep accepted uniform draws and map rejected quantiles uniformly across the union."""
    low, high = limits
    before, after = low, high
    for a, b in bands:
        if a <= share <= b:
            return share, (a, b)
        if b < share:
            before = b
        elif a > share:
            after = a
            break
    q = (share - before) / (after - before)
    total = sum(b - a for a, b in bands)
    if not total:
        band = bands[min(int(q * len(bands)), len(bands) - 1)]
        return band[0], band
    distance = q * total
    for a, b in bands:
        if distance <= b - a:
            return min(b, a + distance), (a, b)
        distance -= b - a
    return bands[-1][1], bands[-1]


def plan(scene, refine_peak):
    """Predict item 21's own draws without consuming its stream. The return is built after this placement."""
    run = scene.runs.get(KEY)
    if not run or not run.applied:
        return
    rng = deepcopy(run.rng)
    w, r = scene.window, scene.rules
    for c in scene.curves:
        narrow = min(ev.p["width_K"] for ev in c.events)
        limits = step_limits(w.width, narrow, run.settings["step"], MAX_POINTS)
        share = run.mutator.params["step"].draw(rng, limits)
        spacing = share * narrow
        reached = math.floor(intervals(w.width, spacing)) * spacing
        if reached >= w.width - r.margin_K or not c.drawn_events:
            continue
        fit_centers(scene, c, reached, narrow, share, limits, refine_peak)


def fit_centers(scene, curve, reached, narrow, share, limits, refine_peak):
    """Signed temperatures increase in scan order. Pack forward to find the required span, then
    work backwards from the last real sample, moving only events whose current center no longer fits."""
    w, r = scene.window, scene.rules
    sign = 1 if curve.direction == "heating" else -1
    start = w.start if sign == 1 else -(w.start + w.width)
    events = sorted(curve.drawn_events, key=lambda ev: sign * ev.center)
    gap = curve.info.get("event-gap", {}).get("share", [1.0])[0]
    spans = []
    for ev in events:
        reach = ev.reach(w.width, r.reach_level)
        if not ev.is_step:
            # A tabulated peak reach can end just inside the actual 2% crossing at the new edge.
            side = reached + start - sign * ev.center
            edge = np.array([side, -side] if r.mirror_shift is not None else [sign * side])
            if side <= 0 or np.max(np.abs(ev.profile(ev.center + edge))) > ev.height * r.reach_level:
                reach = refine_peak(ev, reach, w.width, r.reach_level, r.mirror_shift is not None)
        spans.append(reach[::sign])
    if all(sign * ev.center + b <= start + reached for ev, (_, b) in zip(events, spans)):
        return

    earliest, distances = [], []
    for i, (a, b) in enumerate(spans):
        distance = gap * (spans[i - 1][1] + a) if i else 0
        first = start + r.margin_K + a
        if i:
            first = max(first, earliest[-1] + distance)
        distances.append(distance)
        earliest.append(first)
    needed = max(x + b for x, (_, b) in zip(earliest, spans)) - start
    if reached < needed:
        chosen, _ = covering_step(w.width, narrow, limits, share, needed, curve.index)
        curve.info.setdefault(KEY, {})["required_K"] = [needed]
        spacing = chosen * narrow
        reached = math.floor(intervals(w.width, spacing)) * spacing

    edge = min(start + reached, start + w.width - r.margin_K)
    for i in reversed(range(len(events))):
        ev = events[i]
        upper = edge - spans[i][1]
        if i + 1 < len(events):
            following = sign * events[i + 1].center
            upper = min(upper, following - distances[i + 1])
            if following - upper < distances[i + 1]:
                upper = math.nextafter(upper, -math.inf)
        if sign * ev.center <= upper:
            continue
        lower = earliest[i]
        if upper < lower and lower - upper <= 8 * math.ulp(max(abs(start), w.width)):
            upper = lower  # roundoff in the two opposite tight packings
        if not ev.is_step:
            # A numerical root can be a few ulps on the wrong side of the measured level.
            previous = ev.center

            def covered(x):
                ev.p["event_C"] = sign * x
                return abs(ev.profile(np.array([sign * edge]))[0]) / ev.height <= r.reach_level

            try:
                if upper > lower and not covered(upper) and covered(lower):
                    upper = boundary(lower, upper, covered)
            finally:
                ev.p["event_C"] = previous
        requested = (lower, sign * ev.center)
        allowed = (lower, upper)
        if sign < 0:
            requested, allowed = (-requested[1], -lower), (-upper, -lower)
        r.constrain(KEY, "center_C", requested, allowed, "Keep the 2% span inside the recorded temperatures",
                    curve=curve.index, event=ev.index)
        # Round into the feasible interval so a 2% crossing at the last sample stays on its measured side.
        ev.p["event_C"] = sign * math.nextafter(upper, lower)
