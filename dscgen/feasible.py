"""Narrow a draw using the current panel without changing the configured interval or any other stream."""
import math

from .scene import PlotFailed


def draw_from(m, name, options, *, into=None):
    """Draw and record one value using the parameter's usual distribution on its remaining domain."""
    value = m.mutator.params[name].draw(m.rng, options)
    m.record(name, value, into)
    return value


def boundary(good, bad, fits):
    """Last feasible value towards the bad end of a monotone interval, including rounding at the boundary."""
    while True:
        mid = (good + bad) // 2 if isinstance(good, int) else good + (bad - good) / 2
        if mid == good or mid == bad:
            return good
        if fits(mid):
            good = mid
        else:
            bad = mid


def bounded(scene, m, name, fits, reason, *, lower=False, into=None, requested=None, **scope):
    """Narrow a monotone interval at its upper (or lower) end. Test endpoints before any search."""
    requested = m.settings[name] if requested is None else requested
    good, bad = reversed(requested) if lower else requested
    if fits(bad):
        return draw_from(m, name, requested, into=into)
    if not fits(good):
        raise PlotFailed(f"{m.mutator.key}: {reason} ({name} {requested}, {scope})")
    edge = boundary(good, bad, fits)
    allowed = (edge, math.inf) if lower else (-math.inf, edge)
    limits = scene.rules.constrain(m.mutator.key, name, requested, allowed, reason, **scope)
    return draw_from(m, name, limits, into=into)


def packed(scene, m, name, n, room, reason, **scope):
    """Draw n positive shares with sum strictly below room. Reserve every undrawn share's minimum.
    Random priority avoids systematically giving the first part more space than the last."""
    low, high = m.settings[name]
    if n * high < room:
        return [m.draw(name) for _ in range(n)]
    spare = math.nextafter(room, -math.inf) - n * low
    values = [low] * n
    for i in m.rng.permutation(n).tolist():
        limits = scene.rules.constrain(m.mutator.key, name, (low, high), (low, low + max(0, spare)),
                                       reason, part=i, **scope)
        values[i] = m.mutator.params[name].draw(m.rng, limits)
        spare -= values[i] - low
    for value in values:
        m.record(name, value)
    return values
