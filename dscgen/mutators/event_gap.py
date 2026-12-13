"""Item 2, event-gap. Choose an order that admits all the drawn events, then place each center uniformly within
the interval that still admits the rest. The minimum separation is a share of the touching distance."""
import math

import numpy as np

from .. import recording, streams, width_budget
from ..mutator import Mutator
from ..params import FloatRange
from ..scene import PlotFailed
from ..stages import redraw_events, refine_peak


def too_close(centers, reaches, share):
    """Check the final coordinates, including rounding on conversion to absolute temperatures."""
    order = np.argsort(centers, kind="stable")
    return any(centers[b] - centers[a] < share * (reaches[a][1] + reaches[b][0])
               for a, b in zip(order[:-1], order[1:]))


def latest_centers(reaches, share, room, order, pad):
    """Pack from the far edge. Each latest center leaves enough room for every event after it."""
    limit = room
    latest = []
    for i in reversed(order):
        left, right = reaches[i]
        center = min(room - right, limit - share * right) - pad
        if center < left + pad:
            return None
        latest.append(center)
        limit = center - share * left
    return latest[::-1]


def feasible_order(reaches, share, room, priority, pad=0.0):
    """Try the random order first. Otherwise, for each subset keep the smallest attainable last center + δr.
    Larger values can only delay the next center. Reconstruct in random priority order among feasible choices.
    O(n · 2**n) time and O(2**n) space only if the permutation fails and n is within item 1's limit of eight."""
    latest = latest_centers(reaches, share, room, priority, pad)
    if latest is not None:
        return priority, latest
    n = len(reaches)
    if n > width_budget.MAX_EVENTS or share * sum(a + b for a, b in reaches) > room:
        return None
    best = [math.inf] * (1 << n)
    best[0] = 0.0
    for mask in range(1, len(best)):
        for i, (left, right) in enumerate(reaches):
            bit = 1 << i
            if mask & bit:
                center = max(left, best[mask ^ bit] + share * left) + pad
                if center + right + pad <= room:
                    best[mask] = min(best[mask], center + share * right)
    if not math.isfinite(best[-1]):
        return None
    mask, limit = len(best) - 1, room
    order, latest = [], []
    while mask:
        for i in reversed(priority):
            if mask & (1 << i):
                left, right = reaches[i]
                center = min(room - right, limit - share * right) - pad
                if max(left, best[mask ^ (1 << i)] + share * left) + pad <= center:
                    order.append(i)
                    latest.append(center)
                    mask ^= 1 << i
                    limit = center - share * left
                    break
        else:
            return None  # no representable interval left at this precision
    return order[::-1], latest[::-1]


def draw_centers(reaches, share, lo, hi, rng):
    """Choose a direction, an order and uniform quantiles independently of the widths. A few ulps protect
    separations when converting back to °C. Exact fits can still use the closed intervals without padding."""
    n = len(reaches)
    reverse = n > 1 and rng.uniform() < 0.5
    spans = [(b, a) for a, b in reaches] if reverse else reaches
    priority = rng.permutation(n).tolist() if n > 1 else [0]
    fractions = None
    for pad in (8 * max(math.ulp(lo), math.ulp(hi), math.ulp(hi - lo)), 0.0):
        plan = feasible_order(spans, share, hi - lo, priority, pad)
        if plan is None:
            continue
        order, latest = plan
        if fractions is None:
            fractions = [float(rng.uniform()) for _ in reaches]
        centers, previous = [None] * n, 0.0
        for i, upper in zip(order, latest):
            left, right = spans[i]
            lower = max(left, previous + share * left) + pad
            center = lower + fractions[i] * max(0.0, upper - lower)
            centers[i] = hi - center if reverse else lo + center
            previous = center + share * right
        if (all(x - a >= lo and x + b <= hi for x, (a, b) in zip(centers, reaches))
                and not too_close(centers, reaches, share)):
            return centers, reverse
    return None


def share_cap(spans, room, low, high):
    """Largest feasible δ in [low, high] at the minimum widths, or None for an infeasible shape draw."""
    n = len(spans)
    if n < 2:
        return high
    if all(span == spans[0] for span in spans):
        length = sum(spans[0])
        cap = (room / length - 1) / (n - 1)
        if cap < low and length * (1 + (n - 1) * low) > room + 8 * math.ulp(room):
            return None
        return min(high, max(low, cap))
    priority = list(range(n))
    if feasible_order(spans, high, room, priority) is not None:
        return high
    if feasible_order(spans, low, room, priority) is None:
        return None
    # Feasibility is monotone: decreasing δ only relaxes each separation in a given order.
    # Keep the feasible endpoint until there is no representable value between the bounds.
    while low < (mid := (low + high) / 2) < high:
        if feasible_order(spans, mid, room, priority) is None:
            high = mid
        else:
            low = mid
    return low


def draw_share(scene, curve, m):
    """Draw once per curve, after a shape draw admits at least the requested minimum separation."""
    w, r = scene.window, scene.rules
    room = w.start + w.width - r.margin_K - (w.start + r.margin_K)
    low, high = m.settings["share"]
    events = curve.drawn_events
    if low == high or not 2 <= len(events) <= width_budget.MAX_EVENTS or any(ev.wrappers for ev in events):
        return m.draw("share", into=curve), 1
    narrow = tuple(map(min, zip(*(r.width_limits(scene, ev)[:2] for ev in events))))
    available = recording.available_room(scene, w.width, r.margin_K, narrow)
    reason = "Reserve both outer ends and all separations at minimum widths"
    if available < room:
        reason += f" within {available:.9g} K covered by whole recording intervals"
        room = available
    for trial in range(1, r.max_tries + 1):
        spans = []
        peaks = []
        for ev in curve.drawn_events:
            minimum = r.width_limits(scene, ev)[0]
            if ev.is_step and "step-overshoot" not in ev.info:
                spans.append((minimum * math.atanh(1 - 2 * r.reach_level) / 2,) * 2)
                continue
            reach = ev.reach(w.width, r.reach_level)
            if not ev.is_step:
                peaks.append((len(spans), ev, reach, minimum))
            spans.append(tuple(x * minimum / ev.p["width_K"] for x in reach))
        cap = None
        # As in fit_widths, avoid solving every peak crossing for a manifestly overfull draw.
        bound = max(max(map(sum, spans)), low * sum(map(sum, spans)))
        if bound <= room * (1 + width_budget.TABLE_ERROR):
            for i, ev, reach, minimum in peaks:
                exact = refine_peak(ev, reach, w.width, r.reach_level, r.mirror_shift is not None, exact=True)
                spans[i] = tuple(x * minimum / ev.p["width_K"] for x in exact)
            cap = share_cap(spans, room, low, high)
        if cap is not None:
            limits = r.constrain("event-gap", "share", (low, high), (0, cap), reason, curve=curve.index)
            share = m.mutator.params["share"].draw(m.rng, limits)
            m.record("share", share, into=curve)
            return share, trial
        if all(ev.is_step and ("step-overshoot" not in ev.info or width_budget.fixed_step(scene)) for ev in events):
            break
        if trial < r.max_tries:
            redraw_events(scene, curve)
    raise PlotFailed(f"curve {curve.index}: {len(events)} events found no places at minimum share {low:g} "
                     f"and minimum widths in {trial} draws, {room:g} K available")


def place_apart(scene, curve, share, rng, first_trial=1):
    """Keep the first widths admitting an order, drawing the parameters again only if placement fails."""
    w, r = scene.window, scene.rules
    lo, hi = w.start + r.margin_K, w.start + w.width - r.margin_K
    room, n = hi - lo, len(curve.events)
    best = math.inf
    for trial in range(first_trial, r.max_tries + 1):
        reaches = [ev.reach(w.width, r.reach_level) for ev in curve.events]
        # Each span and the sum of scaled spans are lower bounds on the required space.
        bound = max(max(a + b for a, b in reaches), share * sum(a + b for a, b in reaches))
        result = None
        if bound <= room:
            reaches = [reach if ev.is_step or not ev.drawn else
                       refine_peak(ev, reach, w.width, r.reach_level, r.mirror_shift is not None)
                       for ev, reach in zip(curve.events, reaches)]
            bound = max(max(a + b for a, b in reaches), share * sum(a + b for a, b in reaches))
            result = draw_centers(reaches, share, lo, hi, rng) if bound <= room else None
        if result is None:
            fitted = width_budget.fit_widths(scene, curve, reaches, room, refine_peak,
                                            share=share, feasible_order=feasible_order)
            if fitted is not None:
                result = draw_centers(fitted, share, lo, hi, rng)
        if result is not None:
            centers, reverse = result
            for ev, center in zip(curve.events, centers):
                ev.p["event_C"] = center
            curve.events.sort(key=lambda ev: ev.center)
            for j, ev in enumerate(curve.events):
                ev.index = j
            curve.info.setdefault("event-gap", {}).update(
                method=["conditional"], draw=[trial], from_edge=["right" if reverse else "left"])
            return
        best = min(best, bound)
        if trial < r.max_tries:
            redraw_events(scene, curve)
    detail = "all sampled widths exceed the available space" if best > room else "no valid order found"
    raise PlotFailed(f"curve {curve.index}: {n} events found no places at least {share} of their reach apart "
                     f"in the {w.width:g} K window in {r.max_tries} draws. Between {r.margin_K:g} K margins: "
                     f"{room:g} K available at level {r.reach_level:g}, minimum space lower bound {best:.9g} K, "
                     f"{detail}")


def apply(scene, m):
    shares = {}  # curve index -> δ, drawn when the curve is first placed (curves may be added after this runs)

    def place(scene, curve):
        trial = 1
        if curve.index not in shares:
            shares[curve.index], trial = draw_share(scene, curve, m)
        place_apart(scene, curve, shares[curve.index], streams.placement(scene.key, curve.index), trial)

    scene.rules.set("event-gap", "place", place)


def warn(settings, cfg):
    """Crowded settings can require repeated draws of the widths."""
    count = cfg.mutators.get("event-number", {})
    if not count.get("on"):
        return []
    share, events = settings["share"][1], count["count"][1]
    head = (f"share up to {share:g} with up to {events} events per curve (event-number): widths may need redraws "
            f"to admit a placement")
    out = []
    if share > 0.4 and events >= 7:
        out.append(f"{head} (seven or more events must all fit between the margins)")
    if share >= 0.8 and events >= 6:
        out.append(f"{head} (at share 1 the events cannot overlap)")
    return out


MUTATOR = Mutator(
    number=2, _stream_id=5, key="event-gap", stage="events", title="Places of events", apply=apply, warn=warn,
    params={"share": FloatRange(lo=0, lo_open=True, hi=1)},
)
