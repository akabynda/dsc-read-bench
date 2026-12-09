"""Item 10, step-width: the width of the sloped part of every drawn step (the span of the tangent at its midpoint,
generator.step_shape's width) is a random share of the window's width from [A, B]. Like every width the generator
draws, it is written for the base 100 K window, as share × 100 K: item 30 scales the widths with the window it draws,
so the share holds with it too. The generator does not tie the bow of the baseline to a step's width, so it stays. A
plot whose only event is such a step places it as several events are placed, whole inside the window."""
import math

from .. import stages
from .._bench import generator
from ..mutator import Mutator
from ..params import FloatRange

ROOM = 1 - 2 * stages.MARGIN_K / generator.WINDOW_K  # the window's share between the 5 K margins
# The widest step, as a share of the window, whose reach at the 2 % level (both sides: width · artanh(0.96)) fits
# between the margins: 0.463.
WIDEST = ROOM / math.atanh(1 - 2 * stages.REACH)


def apply(scene, m):
    def drawn(scene, curve, ev, j):
        if not ev.is_step or not ev.drawn:
            return
        ev.p["width_K"] = m.draw("width", into=ev) * generator.WINDOW_K  # the step and its reach read p
        scene.rules.place_lone_event = True
    scene.on("event_drawn", drawn)


def widest(cfg):
    """(share, words): the widest step, as a share of the window, that fits it alone, with the biggest bell item 14
    draws when it is on: its height and width at their upper ends, its place at whichever end makes the bell reach
    further."""
    bell = cfg.mutators.get("step-overshoot")
    if not (bell and bell["on"]):
        return WIDEST, "a step"
    from .step_overshoot import lone_reach  # item 14, imported only when it is in the config
    height, width = bell["height"][1], bell["width"][1]
    reach = max(lone_reach(height, place, width, stages.REACH) for place in bell["place"])
    return ROOM / reach, f"a step with step-overshoot's biggest bell (height {height:g}, width {width:g})"


def warn(settings, cfg):
    (a, b), (limit, what) = settings["width"], widest(cfg)
    if a > limit:
        return [f"width A = {a:g}: {what} wider than {limit:.3f} of the window does not fit it even alone, so plots "
                "with such steps are skipped"]
    if b > limit:
        return [f"width B = {b:g}: {what} wider than {limit:.3f} of the window does not fit it even alone, so such "
                "draws are drawn again and the kept widths lean to the narrow end"]
    return []


MUTATOR = Mutator(
    number=10, key="step-width", stage="events", title="Step width", apply=apply, warn=warn,
    params={"width": FloatRange(lo=0, hi=1, lo_open=True, hi_open=True)},
)
