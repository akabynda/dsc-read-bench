"""Item 34, second-quantity: the sample's mass in percent, recorded on heating, is drawn on a scale of its own on the
right, labelled Mass (%). It starts at 100 and falls from left to right in smooth steps, level between them:
M(T) = 100 · Π (1 − Y/100 · S(T)), S the generator's smooth step of tangent span w·W (W: the window's width), shifted
so that it is 0 at the window's start. The steps lie side by side inside the window, each whole at the 2 % level
(±0.973 spans from its middle), the room left split at random into the level stretches before, between and after
them. Each width reserves the remaining steps' minimum spans. Its color is one of the palette's not used by the lines,
and its dash is chosen as the curves' is: drawn from item 64's list when that item is applied, else solid as theirs;
when every palette color is taken, it shares one and takes a dash no curve has, if one is left. It is not a heat-flow
curve: it gets no label rows (decisions.md, point 13). A right axis registered before it (another item's) keeps its
place, and this one stands beyond it."""
import numpy as np
from matplotlib.colors import to_hex

from .._bench import generator
from ..axes import fixed_axes
from ..draw import LineSpec
from ..feasible import bounded, packed
from ..mutator import Mutator
from ..numbers import install
from ..params import FloatRange, IntRange
from ..stages import PALETTE

AXES = "mass"
LABEL = "Mass (%)"
REACH = float(np.arctanh(0.96) / 2)  # a step is within 2 % of its levels beyond its middle ± REACH spans (0.973)
DASH_KEY = "curve-dash"  # item 64: the dash of each curve, drawn from its list `line`
DASHES = {"solid": "-", "dashed": "--", "dotted": ":", "dash-dot": "-."}
NAMED = {"-": "solid", "solid": "solid", "--": "dashed", "dashed": "dashed", ":": "dotted", "dotted": "dotted",
         "-.": "dash-dot", "dashdot": "dash-dot"}  # matplotlib's spellings of a line's dash -> the item's names
GAP_PT = 6.0             # between a right axis' tick numbers and label and the next right axis' line


def mass(T, steps, start):
    """M(T), %: steps are (place °C, loss % of the mass left, tangent span K); each smooth step is 0 at `start`."""
    out = np.full(np.shape(T), 100.0)
    for place, loss, span in steps:
        s0 = generator.step_shape(start, place, span)
        out = out * (1 - loss / 100 * (generator.step_shape(T, place, span) - s0) / (1 - s0))
    return out


def used_colors(spec):
    """Colors of the lines already planned: those given, and matplotlib's cycle colors C0, C1, ... for the curves drawn
    without one."""
    used, auto = set(), 0
    for line in spec.lines:
        if "color" in line.kw:
            used.add(to_hex(line.kw["color"]))
        elif line.color_of is None:
            used.add(to_hex(f"C{auto % 10}"))
            auto += 1
    return used


def check(settings):
    n, width = settings["count"][0], settings["width"][0]
    share = n * 2 * REACH * width
    if share >= 1:
        return (f"{n} steps of width {width:g} take {share:.3g} of the window at least: they cannot lie apart in it "
                f"(count A times width A must be below {1 / (2 * REACH):.3g})")


def right_axes_before(scene, mine):
    """Axes registered before `mine` that share the main axes' box with their numbers on the right: other right
    scales."""
    main = scene.axes["main"]
    outer = {scene.axes[name] for name in fixed_axes(scene)}
    out = []
    for a in scene.axes.values():
        if a is mine:
            break
        # 35 explicitly stands beyond other right scales and measures this scale once it has its label.
        if (a is not main and a not in outer and a.get_position().bounds == main.get_position().bounds
                and a.yaxis.get_ticks_position() == "right"):
            out.append(a)
    return out


def apply(scene, m):
    w = scene.window
    room = 1 / (2 * REACH)
    n = bounded(scene, m, "count", lambda k: k * m.settings["width"][0] < room,
                "The minimum widths must leave gaps between mass steps at the 2% level")
    losses = [m.draw("loss") for _ in range(n)]
    widths = packed(scene, m, "width", n, room, "Reserve the other mass steps' minimum 2% reaches")
    spans = [share * w.width for share in widths]
    used = 2 * REACH * sum(spans)
    x, steps = w.start, []
    for span, loss, room in zip(spans, losses, m.rng.dirichlet(np.ones(n + 1)) * (w.width - used)):
        place = x + room + REACH * span
        x = place + REACH * span
        steps.append((place, loss, span))
        m.record("place_C", place)
    dash = "solid"
    run = scene.runs.get(DASH_KEY)
    if run is not None and run.applied and run.settings.get("line"):
        options = run.settings["line"]
        dash = options[int(m.rng.integers(len(options)))]
    spec = scene.spec
    T = np.linspace(w.start, w.start + w.width, 1001)  # mass steps span the full window, even with items 21 and 25
    free = [col for col in PALETTE if to_hex(col) not in used_colors(spec)]
    color = (free or PALETTE)[int(m.rng.integers(len(free or PALETTE)))]
    m.record("color", to_hex(color))
    if not free:  # every palette color is a curve's: a dash no curve uses, if one is left, tells the line apart
        taken = {NAMED.get(line.kw.get("ls", line.kw.get("linestyle", "-")), "other") for line in spec.lines
                 if line.curve is not None}
        left = [name for name in DASHES if name not in taken]
        if left:
            dash = left[int(m.rng.integers(len(left)))]
    m.record("line", dash)
    kw = {"color": color, "lw": scene.curves[0].line_kw.get("lw", 1.2), "ls": DASHES.get(dash, "-")}
    spec.lines.append(LineSpec(None, scene.units.x(T), mass(T, steps, w.start), kw, axes=AXES))

    def add(scene, fig, axes):
        ax = scene.register_axes(AXES, axes["main"].twinx(), rows=False)
        ax.set_ylabel(LABEL)
        install(ax, {}, scene.spec.numbers)

    def ticks(scene, fig, axes):
        # A twin contributes to autoscaling on the shared x axis. Keep the DSC range even on a coarse grid.
        main = axes["main"]
        axes[AXES].dataLim.intervalx = main.dataLim.intervalx
        main.autoscale_view(scaley=False)
        if not right_axes_before(scene, axes[AXES]):
            axes["main"].tick_params(which="both", right=False)  # the right side holds this scale's ticks only

    def beyond(scene, fig, axes):
        ax = axes[AXES]
        before = right_axes_before(scene, ax)
        if not before:
            return
        renderer = fig.canvas.get_renderer()
        edge = axes["main"].get_window_extent(renderer).x1
        far = max(a.yaxis.get_tightbbox(renderer).x1 for a in before) - edge
        offset = far * 72 / fig.dpi + GAP_PT
        ax.spines["right"].set_position(("outward", offset))
        m.record("offset_pt", offset)

    scene.on("draw_axes", add)
    scene.on("draw_curves", ticks)
    scene.on("draw_labels", beyond)


MUTATOR = Mutator(
    number=34, _stream_id=52, key="second-quantity", stage="draw", title="Mass curve on the right",
    apply=apply, check=check,
    params={"count": IntRange(lo=1),
            "loss": FloatRange(lo=0, hi=100, lo_open=True, hi_open=True),
            "width": FloatRange(lo=0, hi=1, lo_open=True, hi_open=True)},
)
