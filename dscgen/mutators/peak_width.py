"""Item 9, peak-width: the width at half height of every drawn peak is a random share of the window's width from [A, B].
Like every width the generator draws, it is written for the base 100 K window, as share × 100 K: item 30 scales the
widths with the window it draws, so the share holds with it too. The bend of the baseline drawn with the peak follows
the new width by generator.draw_params' rule. A plot whose only event is such a peak places it as several events are
placed, whole inside the window."""
import math

from .. import stages
from .._bench import generator
from ..mutator import Mutator
from ..params import FloatRange

BOW_WIDTH_K = 10  # generator.draw_params: the bow drawn with a peak wider than this is scaled by (10 K / width)²
ROOM = 1 - 2 * stages.MARGIN_K / generator.WINDOW_K  # the window's share between the 5 K margins
# The widest Gaussian peak, as a share of the window, whose reach at the 2 % level (both sides: width · √(ln 50 / ln 2))
# fits between the margins: 0.379. Skewed peaks reach further and fit only narrower.
WIDEST = ROOM / math.sqrt(math.log(1 / stages.REACH) / math.log(2))


def bow_factor(width_K):
    """generator.draw_params' factor of the bow drawn with a peak of this width at half height."""
    return min(1, (BOW_WIDTH_K / width_K) ** 2)


def apply(scene, m):
    def drawn(scene, curve, ev, j):
        if ev.is_step or not ev.drawn:
            return
        width = m.draw("width", into=ev) * generator.WINDOW_K
        ev.p["bow"] *= bow_factor(width) / bow_factor(ev.p["width_K"])
        ev.p["width_K"] = width  # the generator's peak and its reach read the width from p
        scene.rules.place_lone_event = True
    scene.on("event_drawn", drawn)


def widest(cfg):
    """(share, words): the widest Gaussian peak, as a share of the window, that fits it alone, with the longest feet
    item 12 draws when it is on (its share and stretch at their upper ends). Item 11 keeps a Gaussian peak's whole
    reach: it lengthens one side as much as it shortens the other."""
    foot = cfg.mutators.get("peak-foot-left")
    if not (foot and foot["on"]):
        return WIDEST, "a Gaussian peak"
    from .peak_foot_left import lone_reach  # item 12, imported only when it is in the config
    u, k = foot["share"][1], foot["stretch"][1]
    return ROOM / lone_reach(u, k, stages.REACH), f"a Gaussian peak with peak-foot-left's longest feet ({u:g}, {k:g})"


def warn(settings, cfg):
    (a, b), (limit, what) = settings["width"], widest(cfg)
    if a > limit:
        return [f"width A = {a:g}: {what} wider than {limit:.3f} of the window does not fit it even alone (a skewed "
                "one only narrower), so plots with such peaks are skipped"]
    if b > limit:
        return [f"width B = {b:g}: {what} wider than {limit:.3f} of the window does not fit it even alone, so such "
                "draws are drawn again and the kept widths lean to the narrow end"]
    return []


MUTATOR = Mutator(
    number=9, key="peak-width", stage="events", title="Peak width", apply=apply, warn=warn,
    params={"width": FloatRange(lo=0, hi=1, lo_open=True, hi_open=True)},
)
