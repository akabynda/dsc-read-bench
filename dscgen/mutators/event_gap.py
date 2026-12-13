"""Item 2, event-gap: neighbouring events of a curve may overlap. Each event gets a random place of its own, independent
of the others, at which it lies whole between the margins from the window edges; if two neighbours stand closer than a
share δ of the distance at which the left one ends where the right one begins, the curve's events are drawn again,
params and places. δ is drawn once per curve. It replaces the core's side-by-side placement (scene.rules.place); the
right answers stay those of each event alone."""
import numpy as np

from ..mutator import Mutator
from ..params import FloatRange
from ..scene import PlotFailed
from ..stages import redraw_events


def too_close(centers, reaches, share):
    """Whether two neighbours, in the order of their centers, stand closer than share · (right reach of the left one +
    left reach of the right one)."""
    order = np.argsort(centers, kind="stable")
    for a, b in zip(order[:-1], order[1:]):
        if centers[b] - centers[a] < share * (reaches[a][1] + reaches[b][0]):
            return True
    return False


def place_apart(scene, curve, share, rng):
    """The events of the curve at independent random places, each whole between the margins; drawn again, params and
    places, while any two neighbours are too close. The events are then ordered from the left."""
    w, r = scene.window, scene.rules
    lo, hi = w.mid - w.width / 2 + r.margin_K, w.mid + w.width / 2 - r.margin_K
    for _ in range(r.max_tries):
        reaches = [ev.reach(w.width, r.reach_level) for ev in curve.events]
        if all(left + right <= hi - lo for left, right in reaches):
            centers = [float(rng.uniform(lo + left, hi - right)) for left, right in reaches]
            if not too_close(centers, reaches, share):
                break
        redraw_events(scene, curve)
    else:
        raise PlotFailed(f"curve {curve.index}: {len(curve.events)} events found no places at least {share:.3g} of "
                         f"their reach apart in the {w.width:g} K window in {r.max_tries} draws")
    for ev, center in zip(curve.events, centers):
        ev.p["event_C"] = center
    curve.events.sort(key=lambda ev: ev.center)
    for j, ev in enumerate(curve.events):
        ev.index = j


def apply(scene, m):
    shares = {}  # curve index -> δ, drawn when the curve is first placed (curves may be added after this runs)

    def place(scene, curve):
        if curve.index not in shares:
            shares[curve.index] = m.draw("share", into=curve)
        place_apart(scene, curve, shares[curve.index], m.rng)

    scene.rules.place = place


def warn(settings, cfg):
    """Shares at which many curves find no places in 10000 draws: above 0.4 with up to 7 or 8 events per curve, and
    0.8 or more with up to 6. Each text quotes the failures measured for its own case."""
    count = cfg.mutators.get("event-number", {})
    if not count.get("on"):
        return []
    share, events = settings["share"][1], count["count"][1]
    head = (f"share up to {share:g} with up to {events} events per curve (event-number): many curves find no places "
            f"in 10000 draws and their plots are skipped")
    out = []
    if share > 0.4 and events >= 7:
        out.append(f"{head} (measured: share 0.5 with 8 events failed 26 of 90 curves)")
    if share >= 0.8 and events >= 6:
        out.append(f"{head} (measured with 6 events: share 1 failed 22 of 30 curves, 0.85 failed 4 of 30, 0.7 none "
                   f"of 30)")
    return out


MUTATOR = Mutator(
    number=2, _stream_id=5, key="event-gap", stage="events", title="Places of events", apply=apply, warn=warn,
    params={"share": FloatRange(lo=0, lo_open=True, hi=1)},
)
