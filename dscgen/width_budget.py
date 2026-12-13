"""Fit an overfull curve by drawing widths inside the intervals left by its actual shapes and margins."""
import math

from . import recording, step_bells, streams
from ._bench import generator
from .scene import PlotFailed
from .shapes import TABLE_ERROR, bow_factor

MAX_EVENTS = 8  # the most events on one curve in the author's survey of 198 panels from papers


def _selected(scene, key):
    """Runs are decided before item 1, including the probability gate of each later item."""
    run = scene.runs.get(key)
    return run.settings if run and run.applied else None


def _minimum_span(level, step, low, *, bell=False, reshaped=False):
    """Lower bound on the 2% span across possible shape draws of a given kind."""
    if step:
        # A bell can shorten the right reach, but only extends the left.
        return low * math.atanh(1 - 2 * level) * (0.5 if bell else 1)
    if reshaped:
        # Items 8 and 9 preserve FWHM. The measured half-height points lie inside the crossings.
        return low
    # The Gaussian is the shortest unmodified generator peak at 2% (also the limit in item 6).
    return low * math.sqrt(math.log(1 / level) / math.log(2))


def fixed_step(scene):
    bell = _selected(scene, "step-overshoot")
    return not bell or all(bell[k][0] == bell[k][1] for k in step_bells.NAMES)


def _step_span(scene, low):
    """Lower bound before direction is drawn. A return step reserves both bare sides."""
    level = scene.rules.reach_level
    bell = _selected(scene, "step-overshoot")
    cooling = _selected(scene, "cooling")
    directions = cooling["direction"] if cooling else ["heating"]
    bare = _minimum_span(level, True, low)
    if not bell or "heating" not in directions:
        return bare
    loop = _selected(scene, "return-loop")
    if not fixed_step(scene):
        return bare if loop else bare / 2
    # Each bell crossing has brentq's absolute tolerance 2e-12 per unit width.
    heated = low * (step_bells.lone_reach(*(bell[k][0] for k in step_bells.NAMES), level) - 4e-12)
    if loop:
        heated = max(bare, heated)
    return min(bare, heated) if "cooling" in directions else heated


def available_counts(scene, curve, requested):
    """Exclude only impossible prefixes. Item 23 multiplies all lengths by the same factor."""
    gap = _selected(scene, "event-gap")
    share = gap["share"][0] if gap else 1.0
    margin = 0 if _selected(scene, "event-shift") else scene.rules.margin_K
    peak, step = _selected(scene, "peak-width"), _selected(scene, "step-width")
    reshaped = bool(_selected(scene, "peak-skew") or _selected(scene, "peak-foot-left"))
    level = scene.rules.reach_level
    peak_span = _minimum_span(level, False, peak["width"][0] * generator.WINDOW_K if peak else 2,
                              reshaped=reshaped)
    step_span = None
    spans = []
    steps = True
    narrow = (math.inf, math.inf)
    allowed = [0] if requested[0] == 0 else []
    reasons = []
    for j in range(requested[1]):
        # The same immutable event keys as stages.draw_events, without consuming its parameter streams.
        if curve.index == 0 and j == 0:
            kind = scene.knobs["event"]
        else:
            kind = streams.event(scene.key, curve.index, j).choice(scene.cfg.base["event"])
        if kind == "glass_transition" and step_span is None:
            step_span = _step_span(scene, step["width"][0] * generator.WINDOW_K if step else 3)
        settings = step if kind == "glass_transition" else peak
        limits = (3, 10) if kind == "glass_transition" else (2, 15)
        if settings:
            limits = tuple(x * generator.WINDOW_K for x in settings["width"])
        narrow = tuple(map(min, narrow, limits))
        room = recording.available_room(scene, generator.WINDOW_K, margin, narrow)
        steps = steps and kind == "glass_transition"
        spans.append(step_span if kind == "glass_transition" else peak_span)
        # A step-only curve has identical minimum spans for fixed shapes. A variable bell
        # still reserves the same bare left side (and both sides when there is a return).
        need = step_span * (1 + j * share) if steps else max(max(spans), share * sum(spans))
        if j + 1 < requested[0]:
            continue
        if need > room + 8 * math.ulp(room):
            mode = "found no places" if gap else "did not fit side by side"
            reason = (f"{j + 1} events {mode}: minimum widths need at least {need:.9g} K at level {level:g}, "
                      f"{room:g} K available in the 100 K frame")
            if room < generator.WINDOW_K - 2 * margin:
                reason += " after accounting for whole recording intervals"
            reasons.append(reason)
        else:
            allowed.append(j + 1)
    # A narrower extra event can change the spacing and make a longer prefix attainable again.
    if reasons:
        bounds = (allowed[0], allowed[-1]) if allowed else (0, requested[0] - 1)
        scene.rules.constrain("event-number", "count", requested, bounds, reasons[0],
                              curve=curve.index, counts=allowed)
        if len(allowed) != allowed[-1] - allowed[0] + 1:
            curve.info["event-number"] = dict(allowed=allowed, reasons=reasons)
    return allowed


def width_limits(scene, ev):
    """Effective endpoints in K. Only an applied width mutator replaces generator.draw_params' interval."""
    key = "step-width" if ev.is_step else "peak-width"
    scale = scene.window.width / generator.WINDOW_K
    if key in ev.info:
        low, high = scene.runs[key].settings["width"]
        return low * generator.WINDOW_K * scale, high * generator.WINDOW_K * scale, key
    low, high = (3, 10) if ev.is_step else (2, 15)
    return low * scale, high * scale, "generator"


def record_limits(scene, curve):
    """Only accepted widths, with the final event indices after item 2's sort."""
    for ev in curve.events:
        info = ev.info.get("width-budget")
        if info:
            scene.rules.constrain(info["source"], "width_K", info["requested_K"], info["allowed_K"],
                                  "Fit the 2% reaches and required separation between the recorded margins",
                                  curve=curve.index, event=ev.index)


def width_cap(left, right, before, after, room, share):
    """Largest width w solving max(lw, before + δlw) + max(rw, after + δrw) ≤ room.
    l, r are reaches per K of width. before and after are the occupied distances from the two margins
    to the adjacent packed centers plus δ times their facing reaches. Each of four sums must fit."""
    return min((room - a - b) / (x + y)
               for a, x in ((0, left), (before, share * left))
               for b, y in ((0, right), (after, share * right)))


def _set_width(scene, ev, limits, upper, quantile, rank):
    """Write the selected width once in generator units, including the peak bow and item 6/7 share."""
    low, high, source = limits
    width = low + quantile * (upper - low)
    scale = scene.window.width / generator.WINDOW_K
    if source != "generator":
        a, b = scene.runs[source].settings["width"]
        share = min(b, max(a, width / scene.window.width))
        ev.info[source]["width"] = [share]
        width = share * generator.WINDOW_K * scale
    if not ev.is_step:
        ev.p["bow"] *= bow_factor(width / scale) / bow_factor(ev.p["width_K"] / scale)
    ev.p["width_K"] = width
    ev.info["width-budget"] = dict(source=source, requested_K=[low, high], allowed_K=[low, upper],
                                   width_K=width, rank=rank)


def _invariant_minimum(scene, ev, low):
    """A lower bound valid across shape redraws. Avoid assuming that a random foot or bell is minimal."""
    level = scene.rules.reach_level
    if "step-overshoot" in ev.info and fixed_step(scene):
        return sum(ev.reach(scene.window.width, level)) * low / ev.p["width_K"]
    return _minimum_span(level, ev.is_step, low, bell="step-overshoot" in ev.info,
                         reshaped="peak-skew" in ev.info or "peak-foot-left" in ev.info)


def fit_widths(scene, curve, reaches, room, refine, *, share=1.0, feasible_order=None):
    """Return fresh reaches for a feasible width draw, or None if these shapes cannot be used.
    The two placement rules share the same width calculation. Item 2 also needs a feasible order."""
    events, r, w = curve.events, scene.rules, scene.window
    if len(events) > MAX_EVENTS or any(not ev.drawn or ev.truth is not None or ev.wrappers for ev in events):
        return None  # externally supplied curves, already measured events or non-scaling profiles
    limits = [r.width_limits(scene, ev) for ev in events]
    if any(not low <= ev.p["width_K"] <= high for ev, (low, high, _) in zip(events, limits)):
        return None  # an extension supplied widths of its own
    minimum = [_invariant_minimum(scene, ev, low) for ev, (low, _, _) in zip(events, limits)]
    bound = max(max(minimum), share * sum(minimum))
    if share < 1 and all(ev.is_step and "step-overshoot" not in ev.info for ev in events):
        # Two outer half widths and n−1 separations. Every bare step has the same configured minimum.
        bound = min(minimum) * (1 + (len(events) - 1) * share)
    if bound > room + 8 * math.ulp(room):
        mode = "did not fit side by side" if feasible_order is None else "found no places"
        raise PlotFailed(f"curve {curve.index}: {len(events)} events {mode}: minimum widths need at least "
                         f"{bound:.9g} K at level {r.reach_level:g}, {room:g} K available")
    units, spans = [], []
    for ev, (low, _, _), (a, b) in zip(events, limits, reaches):
        left, right = a / ev.p["width_K"], b / ev.p["width_K"]
        units.append((left, right))
        spans.append((left * low, right * low))
    # A tabulated peak reach may err on the high side too. Resolve borderline fits on the
    # actual profiles, even for fixed widths. The tolerance never expands the room for placement.
    if max(max(map(sum, spans)), share * sum(map(sum, spans))) > room * (1 + TABLE_ERROR):
        return None
    for i, ev in enumerate(events):
        if not ev.is_step:
            a, b = refine(ev, reaches[i], w.width, r.reach_level, r.mirror_shift is not None, exact=True)
            units[i] = a / ev.p["width_K"], b / ev.p["width_K"]
            spans[i] = tuple(x * limits[i][0] for x in units[i])
    if all(low == high for low, high, _ in limits):
        return [ev.reach(w.width, r.reach_level) for ev in events]
    rng = streams.widths(scene.key, curve.index)
    n = len(events)
    # One quantile per original event index. Fixed widths and the order chosen for item 2 do not
    # advance another event's quantile or reassign a quantile to a different shape.
    quantiles = rng.uniform(size=n).tolist()
    order = list(range(n))
    if feasible_order is None:
        if sum(map(sum, spans)) > room:
            return None
    else:
        plan = feasible_order(spans, share, room, rng.permutation(n).tolist())
        if plan is None:
            return None
        order = plan[0]
    # Each width has a random priority independent of temperature order. All unchosen widths stay
    # at their minima while the chosen ones are packed tightly towards the two opposing margins.
    for rank, i in enumerate(rng.permutation(n).tolist()):
        j = order.index(i)
        before = after = 0.0
        for k in order[:j]:
            a, b = spans[k]
            before = max(a, before + share * a) + share * b
        for k in reversed(order[j + 1:]):
            a, b = spans[k]
            after = max(b, after + share * b) + share * a
        cap = width_cap(*units[i], before, after, room, share)
        low, high, _ = limits[i]
        _set_width(scene, events[i], limits[i], max(low, min(high, cap)), quantiles[i], rank)
        spans[i] = tuple(x * events[i].p["width_K"] for x in units[i])
    return [ev.reach(w.width, r.reach_level) for ev in events]
