"""The core of each stage: `prepare` sets the stage's defaults, then the stage's mutators run, then `execute` carries the
defaults out. With every mutator off this is the benchmark's own plot (gen_data.make_one); with several curves or events
the rules of cnn_reader/gen_multi.py and gen_events.py apply.
"""
import colorsys

import numpy as np
from matplotlib.colors import to_hex, to_rgb
from scipy.optimize import brentq

from . import recording, streams, width_budget
from ._bench import generator, render
from .config import KNOBS
from .draw import DrawSpec, ExoNote, Label, Title
from .scene import Curve, Event, PlotFailed, QuadraticBaseline, Units, line_range


# ---------------------------------------------------------------- plot: knob levels, mass, number of curves

def plot_prepare(scene):
    scene.knobs = draw_knobs(scene.key, scene.cfg.base)
    if scene.panel:
        scene.knobs["style"] = scene.panels[0].knobs["style"]  # the look is the figure's
    own = scene.key is scene.seed  # the plot's own streams: the benchmark's own mass function
    scene.mass_mg = render.sample_mass_mg(scene.seed) if own else sample_mass(streams.mass(scene.key))
    scene.rate_K_per_min = render.HEATING_RATE_K_PER_S * 60
    scene.n_curves = 1
    scene.base_rng = streams.base(scene.key)


def draw_knobs(seed, allowed):
    """Knob levels as gen_data.factors draws them. A knob whose list the config narrows is drawn again, from the allowed
    levels, on a stream of its own, so the other knobs keep their draws. seed: the plot seed or a panel's key."""
    rng = streams.knobs(seed)
    knobs = {name: str(rng.choice(levels)) for name, levels in KNOBS.items()}
    for k, (name, levels) in enumerate(KNOBS.items()):
        if list(allowed[name]) != list(levels):
            knobs[name] = str(streams.narrowed_knob(seed, k).choice(allowed[name]))
    return knobs


def sample_mass(rng):
    """render.sample_mass_mg's draw: 3-15 mg, two decimals."""
    return round(float(rng.uniform(3, 15)), 2)


def plot_execute(scene):
    """The curves. Curve 0 has the base knobs and mass; every other curve draws its noise and baseline knobs, from the
    allowed levels, and its own sample mass, each on its own stream."""
    if scene.n_curves < 1:
        raise ValueError(f"a plot needs at least one curve, got {scene.n_curves}")
    scene.curves = [Curve(0, scene.knobs["noise"], scene.knobs["baseline"], rate_K_per_min=scene.rate_K_per_min,
                          mass_mg=scene.mass_mg)]
    for i in range(1, scene.n_curves):
        rng = streams.curve_knobs(scene.key, i)
        scene.curves.append(Curve(i, str(rng.choice(scene.cfg.base["noise"])),
                                  str(rng.choice(scene.cfg.base["baseline"])), rate_K_per_min=scene.rate_K_per_min,
                                  mass_mg=sample_mass(streams.curve_mass(scene.key, i))))


# ---------------------------------------------------------------- events: draw, place, lift

MARGIN_K = 5          # gen_events.MARGIN_K: no event reaches closer than this to the window edge
REACH = 0.02          # gen_events.REACH: an event ends where it is within this share of its height of its levels
LIFT_RATIO = 1 / 5    # gen_multi.MAX_HEIGHT_RATIO: events lower than this share of the highest are lifted to it
SCALED = ("height", "offset", "slope", "bow", "noise_sd")  # gen_multi.SCALED: set relative to the event height
MAX_TRIES = 10_000    # upper bound on draws of a curve's shapes


def events_prepare(scene):
    for c in scene.curves:
        c.count = 1
    r = scene.rules
    r.set("events", "margin_K", MARGIN_K)
    r.set("events", "reach_level", REACH)
    r.set("events", "lift_ratio", LIFT_RATIO)
    r.set("events", "max_tries", MAX_TRIES)
    r.set("events", "place", place_side_by_side)
    r.set("events", "width_limits", width_budget.width_limits)
    r.set("events", "mirror_shift", None)
    r.set("events", "lift", lift_low_events)
    r.set("events", "place_lone_event", False)  # width or window changes can request full placement even for one


def new_event(scene, curve, j, kind, draw_rng, redraw_rng):
    """Event j of the curve: params from draw_rng; drawn again later from redraw_rng. The event_drawn callbacks run once
    the event is complete."""
    ev = Event(generator.draw_params(curve.noise, curve.baseline, kind, draw_rng), drawn=curve.count > 0, index=j)
    ev.rng = redraw_rng
    scene.fire("event_drawn", curve, ev, j)
    return ev


def draw_events(scene, curve):
    """max(count, 1) events. Event 0 of curve 0 is the base event: its type is the base knob and its params the first
    draw of the base stream. Every other event draws its type, from the allowed list, and params on its own stream."""
    curve.events = []
    for j in range(max(curve.count, 1)):
        if curve.index == 0 and j == 0:
            # redraws of the base event take a stream of their own, so the base noise keeps its draws
            ev = new_event(scene, curve, 0, scene.knobs["event"], scene.base_rng, streams.event(scene.key, 0, 0))
        else:
            rng = streams.event(scene.key, curve.index, j)
            ev = new_event(scene, curve, j, str(rng.choice(scene.cfg.base["event"])), rng, rng)
        curve.events.append(ev)


def redraw_events(scene, curve):
    """Draw the params of every event of the curve again, each on its own stream; types stay."""
    curve.events = [new_event(scene, curve, j, ev.kind, ev.rng, ev.rng) for j, ev in enumerate(curve.events)]


def refine_peak(ev, reach, width, level, mirror, *, exact=False):
    """Reserve at least the actual reach on both peak slopes. Preserve the event's reach for other levels."""
    fixed = list(reach)
    for side, sign in enumerate((-1, 1)):
        def excess(x):
            return abs(ev.profile(np.array([ev.center + sign * x]))[0]) / ev.height - level
        # A long foot can reach beyond the window before a narrower width is chosen.
        upper = max(width, 2 * reach[side])
        root = brentq(excess, 0, upper) if excess(upper) <= 0 else upper
        fixed[side] = root if exact else max(fixed[side], root)
    fixed = (max(fixed),) * 2 if mirror else tuple(fixed)
    if fixed != reach:
        old = ev.reach
        original = ev.p["width_K"]

        def refined(span, threshold):
            if threshold != level or span != width:
                return old(span, threshold)
            scale = ev.p["width_K"] / original
            return fixed[0] * scale, fixed[1] * scale

        ev.reach = refined
    return fixed


def refine_edges(scene, curve, centers, reaches):
    """Correct underestimated peak reaches only if the actual profile crosses a margin above the placement level.
    Steps already use closed-form reaches or roots including the overshoot. For a return line allow for the full
    shift towards its destination edge (a neighbour can only shorten it) and reserve both peak slopes on each side."""
    w, r = scene.window, scene.rules
    changed = False
    for i, (ev, center) in enumerate(zip(curve.events, centers)):
        if ev.is_step or not ev.drawn:
            continue
        left, right = reaches[i]
        a = center - (w.start + r.margin_K)
        b = w.start + w.width - r.margin_K - center
        if r.mirror_shift is not None:
            if curve.direction == "heating":  # return on cooling, towards the cold edge
                a -= r.mirror_shift * max(a - right, 0)
            else:
                b -= r.mirror_shift * max(b - left, 0)
            a = b = min(a, b)
        edge = np.abs(ev.profile(ev.center + np.array([-a, b]))) / ev.height
        if max(edge) <= r.reach_level:
            continue
        # A corrected interval needs both ends to preserve a uniform draw's quantile within it.
        fixed = refine_peak(ev, reaches[i], w.width, r.reach_level, r.mirror_shift is not None)
        if fixed != reaches[i]:
            reaches[i] = fixed
            changed = True
    return changed


def place_side_by_side(scene, curve):
    """Keep fitting widths. Otherwise, draw widths reserving the minimum for all remaining events.
    Split the free space by the original Dirichlet fractions."""
    w, r = scene.window, scene.rules
    room = w.width - 2 * r.margin_K
    best, best_trial = float("inf"), 0
    fractions = streams.placement(scene.key, curve.index).dirichlet(np.ones(len(curve.events) + 1))
    for trial in range(1, r.max_tries + 1):
        reaches = [ev.reach(w.width, r.reach_level) for ev in curve.events]
        fitted = False
        while True:
            used = sum(map(sum, reaches))
            if used > room:
                if fitted:
                    break
                candidate = width_budget.fit_widths(scene, curve, reaches, room, refine_peak)
                if candidate is None:
                    break
                reaches, fitted = candidate, True
                continue
            x = w.start + r.margin_K
            centers = []
            for (left, right), gap in zip(reaches, fractions * (room - used)):
                centers.append(x + gap + left)
                x = centers[-1] + right
            if not refine_edges(scene, curve, centers, reaches):
                for ev, center in zip(curve.events, centers):
                    ev.p["event_C"] = center
                return
        if used < best:
            best, best_trial = used, trial
        if trial < r.max_tries:
            redraw_events(scene, curve)
    else:
        raise PlotFailed(f"curve {curve.index}: {len(curve.events)} events did not fit side by side in the "
                         f"{w.width:g} K window in {r.max_tries} draws. Between {r.margin_K:g} K margins: "
                         f"{room:g} K available, minimum total reach at {r.reach_level:g} was {best:.9g} K "
                         f"(draw {best_trial})")


def lift_low_events(scene):
    """gen_events.lift_low_events: events lower than lift_ratio of the highest drawn event of the plot are scaled up to
    it, with the baseline and noise settings drawn with them. Events drawn only for the sizes (item 1, n = 0) are lifted
    too but are not the reference; with no drawn event nothing is lifted."""
    drawn = [ev.height for c in scene.curves for ev in c.drawn_events]
    if not drawn:
        return
    lowest = max(drawn) * scene.rules.lift_ratio
    for ev in (ev for c in scene.curves for ev in c.events):
        scale = max(1.0, lowest / ev.height)
        if scale > 1:
            for q in SCALED:
                ev.p[q] *= scale


def events_execute(scene):
    several = scene.several
    for c in scene.curves:
        draw_events(scene, c)
    base_event = scene.curves[0].events[0]
    drawn_mid = base_event.p["window_mid_C"]
    if several or scene.rules.place_lone_event:
        if scene.window.mid is None:
            scene.window.mid = drawn_mid
        for c in scene.curves:
            scene.rules.place(scene, c)
            width_budget.record_limits(scene, c)
        if several:
            scene.rules.lift(scene)
    elif scene.window.mid is None:
        scene.window.mid = drawn_mid
    else:  # a mutator moved the window: the base event keeps its place in it
        base_event.p["event_C"] += scene.window.mid - drawn_mid
    recording.plan(scene, refine_peak)
    for c in scene.curves:
        for ev in c.events:
            ev.p["window_mid_C"] = scene.window.mid
    scene.fire("events_placed")
    scene.close("event_drawn", "events_placed")


# ---------------------------------------------------------------- curve: grid, baseline, noise, truth

def curve_prepare(scene):
    """Each curve: the window's grid, the baseline and noise settings of its highest event (gen_events.build_curve),
    and the generator's Gaussian noise. Curve 0 takes its noise from the base stream, after the base event."""
    w = scene.window
    for c in scene.curves:
        c.T, c.fine = w.grid(), w.fine()
        owner = c.highest.p
        c.baseline_parts = [QuadraticBaseline(owner["offset"], owner["slope"], owner["bow"], w.mid, w.width / 2)]
        c.noise_sd = owner["noise_sd"]
        c.noise_rng = scene.base_rng if c.index == 0 else streams.noise(scene.key, c.index)
        scene.fire("curve_prepared", c)  # a curve part tied to an event (drawn at the events stage) joins here


def truth_of(ev, fine, rate_K_per_min, direction="heating"):
    """The generator's physical answers for one isolated event."""
    return _truth_and_area(ev, fine, rate_K_per_min, direction)[0]


def _truth_and_area(ev, fine, rate_K_per_min, direction):
    """The generator's constructions on one event alone, on the fine grid (ascending). ΔH is the
    area over the heating rate, as generator.peak_answers computes it at 10 K/min.

    On cooling the recording runs from hot to cold, so the constructions run that way: on the temperatures mirrored,
    -T, ascending in the order of recording. The onset is then on the edge the recording meets first, the hot one; a
    step is measured from its level at the hot end, where the recording starts."""
    deviation = ev.profile(fine)
    if direction == "cooling":
        T, dev = -fine[::-1], deviation[::-1]
        if ev.is_step:
            dev = dev - dev[0]
    elif direction == "heating":
        T, dev = fine, deviation
    else:
        raise ValueError(f"unknown direction of recording {direction!r}")
    back = (lambda t: -t) if direction == "cooling" else (lambda t: t)
    if ev.is_step:
        return {"onset_C": None, "peak_C": None, "dH": None, "tg_C": back(generator.tg_midpoint(T, dev))}, None
    t = generator.peak_answers(T, dev)
    area = np.trapezoid(np.abs(dev), T)  # W/g × K, as in generator.peak_answers
    return {"onset_C": back(t["onset_C"]), "peak_C": back(t["peak_C"]), "dH": float(area / (rate_K_per_min / 60)),
            "tg_C": None}, float(area)


def branch_defaults(scene, b):
    """What a branch takes from its curve when no mutator set it: grids, baseline parts, noise size and model; its own
    noise stream."""
    c = b.parent
    if b.T is None:
        b.T = c.T
    if b.fine is None:
        b.fine = c.fine
    if not b.baseline_parts:
        b.baseline_parts = list(c.baseline_parts)
    if b.noise_sd is None:
        b.noise_sd = c.noise_sd
    if b.noise_model is None:
        b.noise_model = c.noise_model
    if b.noise_rng is None:
        b.noise_rng = streams.branch_noise(scene.key, c.index, b.branch)


def build_curve(scene, c):
    if c.T.ndim != 1 or c.T.size < 2 or not np.all(np.diff(c.T) > 0):
        raise ValueError(f"seed {scene.seed}, curve {c.index}: recorded temperatures must be strictly ascending")
    base = c.baseline_at(c.T)
    events = c.events_at(c.T)
    c.clean = base if events is None else base + events
    c.noise_values = c.noise_model(c.T, c.noise_sd, c.noise_rng)
    c.noisy = c.clean + c.noise_values
    for ev in c.drawn_events:
        ev.truth, ev.profile_area = _truth_and_area(ev, c.fine, c.rate_K_per_min, c.direction)
        scene.fire("truth", c, ev, ev.truth)
    scene.fire("curve_built", c)


def curve_execute(scene):
    """Each curve, then its branches: clean, noise, noisy, right answers; the truth and curve_built callbacks run for
    branches too (curve.branch > 0)."""
    for c in scene.curves:
        build_curve(scene, c)
        for b in c.branches:
            branch_defaults(scene, b)
            scene.fire("curve_prepared", b)
            build_curve(scene, b)
    scene.close("curve_prepared", "truth", "curve_built")


# ---------------------------------------------------------------- layout: units, look, vertical places

# render.draw's three looks: figure size, line and decoration (gen_multi.LOOKS: size and line width with several curves)
LOOKS = {
    "plain": dict(figsize=(7, 4.5), line={"lw": 1.2}, grid={"alpha": 0.3}),
    "printout": dict(figsize=(8, 5), line={"color": "black", "lw": 0.8}, minorticks=True,
                     tick_params={"which": "both", "direction": "in", "top": True, "right": True}),
    "report": dict(figsize=(9, 4), line={"color": "tab:red", "lw": 1.6}, grid={"ls": "--", "alpha": 0.5},
                   facecolor="#f7f7f7"),
}
LAYOUTS = {"overlaid": 0.0, "shifted": 0.4, "stacked": 1.05}  # gen_multi: steps in units of the widest curve's range
COLOR_MODES = ("distinct", "close", "same")
PALETTE = ("tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown", "black")
NAME_FORMATS = ("Curve {}", "Sample {}", "{}")
CORNERS = ("upper left", "upper right", "lower left", "lower right")


def curve_colors(mode, n, rng):
    """gen_multi.curve_colors. With more curves than the palette, the first ones take each palette color once and each
    curve beyond the palette a random color from it (item 60)."""
    if mode == "distinct":
        first = list(rng.choice(PALETTE, min(n, len(PALETTE)), replace=False))
        extra = list(rng.choice(PALETTE, n - len(first))) if n > len(PALETTE) else []
        return [to_hex(c) for c in first + extra]
    base = to_rgb(str(rng.choice(PALETTE)))
    if mode == "same":
        return [to_hex(base)] * n
    h, s, v = colorsys.rgb_to_hsv(*base)
    return [to_hex(colorsys.hsv_to_rgb((h + rng.uniform(-0.02, 0.02)) % 1, np.clip(s + rng.uniform(-0.12, 0.12), 0, 1),
                                       np.clip(v + rng.uniform(-0.12, 0.12), 0, 1))) for _ in range(n)]


def letters(i):
    """0 -> A, 25 -> Z, 26 -> AA: names continue in order past Z."""
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(ord("A") + r) + s
    return s


def curve_names(fmt, n):
    """gen_multi.curve_labels: Curve 1, Sample A or 1, continued in order (Sample D, Sample E, ...)."""
    return [fmt.format(letters(i) if fmt.startswith("Sample") else i + 1) for i in range(n)]


def place_by_steps(scene):
    """gen_multi.place_vertically: curves move apart by the layout's step, in a random order, each centered between its
    top and bottom over all its lines, branches included; the overlaid layout leaves them where the generator put
    them. Sets each curve's shift, W/g, and returns the layout's name for the label column."""
    name = scene.layout["drawn_layout"]
    step = LAYOUTS[name]
    if step != 0:
        ranges = [line_range(c, lambda line: line.noisy) for c in scene.curves]
        widest = max(high - low for low, high in ranges)
        for c, (low, high), level in zip(scene.curves, ranges, scene.layout["levels"]):
            c.shift = -(high + low) / 2 + level * step * widest
    return name


def default_y_map(scene, c):
    """W/g -> plot units for curve c: its vertical shift, then the plot's units and sign with its own sample mass
    (render.convert)."""
    return lambda v: scene.units.y(v + c.shift if c.shift else v, c.mass_mg)


def layout_prepare(scene):
    k = scene.knobs
    scene.units = Units(x_unit="K" if k["units"] == "K_Wg" else "°C", y_unit="W/g" if k["units"] == "K_Wg" else "mW",
                        per_mass=k["units"] == "C_mW", exo_up=k["convention"] == "exo_up")
    look = LOOKS[k["style"]]
    spec = DrawSpec(figsize=look["figsize"], grid=look.get("grid"), minorticks=look.get("minorticks", False),
                    tick_params=look.get("tick_params"), facecolor=look.get("facecolor"),
                    xlabel=Label("Temperature", scene.units.x_unit),
                    ylabel=Label("Heat flow", scene.units.y_unit),
                    title=Title(masses=[c.mass_mg for c in scene.curves],
                                rates=[c.rate_K_per_min for c in scene.curves],
                                directions=[c.direction for c in scene.curves], wrap=len(scene.curves) > 1),
                    title_kw={"fontsize": 10})
    spec.exo = ExoNote(exo_up=scene.units.exo_up)
    spec.ylabel.exo = spec.exo.label_text = spec.exo.text(90)  # "exo up" or "exo down", as render.draw writes it
    scene.spec = spec
    scene.rules.set("layout", "place_vertically", place_by_steps)
    for c in scene.curves:
        c.y_map = default_y_map(scene, c)
    n = len(scene.curves)
    if n == 1:
        scene.curves[0].line_kw = dict(look["line"])
        scene.layout = {}
        return
    # Several curves: gen_multi's rules, drawn on the layout stream in a fixed order whatever is used later.
    rng = streams.layout(scene.key)
    layout = str(rng.choice(tuple(LAYOUTS)))
    mode = str(rng.choice(COLOR_MODES))
    legend = bool(rng.random() < 0.5)
    levels = rng.permutation(n)
    colors = curve_colors(mode, n, rng)
    names = curve_names(NAME_FORMATS[int(rng.integers(len(NAME_FORMATS)))], n)
    corner = str(rng.choice(CORNERS))
    scene.layout = {"layout": layout, "drawn_layout": layout, "colors": mode, "legend": legend,
                    "levels": [int(v) for v in levels], "corner": corner if legend else ""}
    for c, color, name in zip(scene.curves, colors, names):
        c.name = name
        c.label = name if legend else ""
        c.line_kw = {"color": color, "lw": look["line"]["lw"], "label": name if legend else None}
    if legend:
        spec.legend = {"loc": corner, "fontsize": 8}
        spec.corners_taken.add(corner)


def layout_execute(scene):
    """Vertical places (several curves), then every curve through its y_map into plot units. The layout column takes
    the name the placement rule returns ("" for None)."""
    from .draw import LineSpec
    if len(scene.curves) > 1:
        scene.layout["layout"] = scene.rules.place_vertically(scene) or ""
    for c in scene.curves:
        for line in c.lines:
            if line.y_map is None:
                line.y_map = c.y_map  # a branch: its curve's map, so it moves with it
            line.x, line.y, line.y_clean = scene.units.x(line.T), line.y_map(line.noisy), line.y_map(line.clean)
    scene.spec.lines = [LineSpec(c.index, c.x, c.y, c.line_kw) for c in scene.curves]
    branch_kw = {c.index: {k: v for k, v in c.line_kw.items() if k not in ("color", "label")} for c in scene.curves}
    scene.spec.lines += [LineSpec(c.index, b.x, b.y, branch_kw[c.index], color_of=c.index, branch=b.branch)
                         for c in scene.curves for b in c.branches]
    scene.fire("layout_done")
    scene.close("layout_done")
