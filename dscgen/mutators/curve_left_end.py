"""Item 25, curve-left-end: each curve's recording starts and ends inside the window. Each end moves inward from its
window edge by a share of the way to the curve's nearest event: from the left edge to the start of its first event,
from the end of its last event to the right edge; the share is drawn from [A, B] for each end of each curve. An event
starts and ends where its reach at the core's level (rules.reach_level, 2 % of its height) ends, so events stay whole;
a curve with no drawn event uses the event drawn for its sizes (as item 21 does).

The recorded grid c.T, whatever set it, is cut before the curve is built (order 10001: after item 21, which sets the
grid last in the curve stage): it keeps its points from the last one at or before the new start to the first one at or
after the new end, so the events stay whole on a coarse grid too. The noise and the parts tied to the record's ends
(item 16 reads c.T when the curve is built) follow the new ends. The truth grid stays the window's. The
temperature axis keeps its limits: at draw_curves each side of spec.limits["x"] still taken from the data gets the
limit the uncut grids would give, with the axis's margins; the vertical axis follows the drawn curves."""
import numpy as np

from ..mutator import Mutator
from ..params import FloatRange
from ..scene import PlotFailed

TOLERANCE_K = 1e-9  # a grid point this close inside a new end counts as on it: the ends are computed in floats


def event_span(curve, width, level):
    """(start of the first event, end of the last), °C, by the events' reach at `level` on a span of `width` K. A curve
    with no drawn event takes the event drawn for its sizes."""
    starts, ends = [], []
    for ev in curve.drawn_events or curve.events:
        left, right = ev.reach(width, level)
        starts.append(ev.center - left)
        ends.append(ev.center + right)
    return min(starts), max(ends)


def new_ends(window_start, window_end, first_start, last_end, left_share, right_share):
    """The recording's new ends, °C: each moved inward from its window edge by its share of the way to the nearest
    event; no way when that event reaches past the edge."""
    return (window_start + left_share * max(first_start - window_start, 0.0),
            window_end - right_share * max(window_end - last_end, 0.0))


def cut_grid(T, low, high):
    """The points of T (ascending) from the last one at or before `low` to the first one at or after `high`: the
    recording covers [low, high] whatever its step. Where T starts after `low` or ends before `high`, its own end."""
    first = max(int(np.searchsorted(T, low + TOLERANCE_K, side="right")) - 1, 0)
    last = min(int(np.searchsorted(T, high - TOLERANCE_K, side="left")), T.size - 1)
    return T[first:last + 1]


def keep_x_limits(scene, ax, whole):
    """Each side of the temperature axis still taken from the data gets the limit of the data drawn on the main axes
    together with the uncut grids of its curves, with the axis's margins: the limits as they were before the cut."""
    lim = scene.spec.limits["x"]
    ends = [scene.units.x(t) for c, t0, t1 in whole if c.axes_name == "main" for t in (t0, t1)]
    if None not in lim.limits or not ends:
        return
    low, high = ax.dataLim.intervalx
    low, high = lim.resolve(min(low, min(ends)), max(high, max(ends)))
    lim.limits = tuple(new if old is None else old for old, new in zip(lim.limits, (low, high)))


def apply(scene, m):
    w = scene.window
    whole = []
    for c in scene.curves:
        left, right = m.draw("shift", into=c), m.draw("shift", into=c)
        low, high = new_ends(w.start, w.start + w.width, *event_span(c, w.width, scene.rules.reach_level), left, right)
        T = cut_grid(c.T, low, high)
        if T.size < 2:
            raise PlotFailed(f"curve-left-end: curve {c.index} keeps {T.size} recorded point(s) between "
                             f"{low:.4g} and {high:.4g} °C")
        whole.append((c, float(c.T[0]), float(c.T[-1])))
        c.T = T
        m.record("ends_C", [low, high], into=c)
    scene.on("draw_curves", lambda scene, fig, axes: keep_x_limits(scene, axes["main"], whole))


MUTATOR = Mutator(
    number=25, _stream_id=32, key="curve-left-end", stage="curve", title="Ends of the curves",
    apply=apply, order=10_001,
    params={"shift": FloatRange(lo=0, hi=1)},
)
