"""Item 10, step-overshoot: on curves recorded on heating, a bell is added to every drawn step, in the step's direction,
as on aged glass: s(T) = h·[S(T; c, w) + ϱ·G(T; c + θ₁·w, θ₂·w)], where S is the step of midpoint c, width w and height
h, and G the generator's Gaussian peak of height 1, top c + θ₁·w and width θ₂·w at half height. ϱ, θ₁ and θ₂ are drawn
for each step when it is drawn; the bell is a part of the curve, not of the event, so the step's right answers are its
own. Placement counts the bell: the step's reach is extended over it, and a plot whose only event is such a step places
it as several events are placed, whole inside the window. The bell joins the baseline parts of the curve itself when
the curve is prepared; branches added by curve.add_branch (a return loop) get none, heating or cooling, since reheating
after cooling through Tg erases the ageing that makes the overshoot."""


from .. import shapes
from ..mutator import Mutator
from ..params import FloatRange
from ..step_bells import KEY, NAMES, drawn_values, reach_with_bell, lone_reach

TAG = "step_overshoot_of"  # attribute of a bell (a baseline part): the step it belongs to


def bell(ev):
    """The bell on step ev, W/g, a function of T tagged with its step; read from the step when the curve is computed."""
    height, place, width = drawn_values(ev)

    def part(T):
        w = ev.p["width_K"]
        return (ev.sign * ev.height * height) * shapes.peak_shape(T, ev.center + place * w, width * w, 0.0)
    setattr(part, TAG, ev)
    return part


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
        scene.rules.set(KEY, "place_lone_event", True)
    scene.on("event_drawn", drawn)
    scene.on("curve_prepared", add_bells)


MUTATOR = Mutator(
    number=10, _stream_id=14, key=KEY, stage="events", title="Overshoot on a step", apply=apply,
    params={"height": FloatRange(lo=0, lo_open=True), "place": FloatRange(lo=0.5, hi=1.5),
            "width": FloatRange(lo=0, hi=2, lo_open=True)},
)
