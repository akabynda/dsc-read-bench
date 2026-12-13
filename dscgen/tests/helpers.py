"""Shared by the dscgen tests: the benchmark's own plot as cnn_reader/gen_data.make_one makes it, and test mutators."""
import contextlib

import numpy as np
from matplotlib.patches import Ellipse

from dscgen import MUTATORS, PlotFailed, load
from dscgen._bench import generator, render
from dscgen.draw import LineSpec, to_pixels
from dscgen.mutator import Mutator
from dscgen.params import Choice, FloatRange, IntRange

KNOB_NAMES = ("noise", "baseline", "event", "convention", "units", "style")


def reference(seed, path):
    """cnn_reader/gen_data.make_one, copied: knob levels from [seed, 2], generator.make_curve, render.convert and
    render.draw, and the label row with the axes geometry read just before the figure is closed."""
    rng = np.random.default_rng([seed, 2])
    f = dict(noise=str(rng.choice(tuple(generator.NOISE_LEVELS))), baseline=str(rng.choice(generator.BASELINES)),
             event=str(rng.choice(generator.EVENTS)), convention=str(rng.choice(render.CONVENTIONS)),
             units=str(rng.choice(render.UNITS)), style=str(rng.choice(render.STYLES)))
    curve = generator.make_curve(f["noise"], f["baseline"], f["event"], seed)
    mass = render.sample_mass_mg(seed)
    T, y, t_label, y_label = render.convert(curve, f["convention"], f["units"], mass)
    title = f"Sample mass {mass} mg, heating rate {render.HEATING_RATE_K_PER_S * 60:g} K/min"
    c = {}
    orig_close = render.plt.close

    def capture_close(fig):
        ax = fig.axes[0]
        x0, y0, w, h = ax.get_position().bounds
        xt, yt = ax.get_xticks(), ax.get_yticks()
        c.update(xlim=ax.get_xlim(), ylim=ax.get_ylim(), pos=(x0, y0, w, h),
                 size=(fig.get_size_inches() * 150).round().astype(int).tolist(),
                 y_offset_text=ax.yaxis.get_offset_text().get_text(),
                 x_step=float(xt[1] - xt[0]), y_step=float(yt[1] - yt[0]))
        orig_close(fig)

    render.plt.close = capture_close
    try:
        render.draw(T, y, t_label, y_label, f["convention"], f["style"], title, path)
    finally:
        render.plt.close = orig_close
    t = curve["truth"]
    row = dict(seed=seed, **f, mass_mg=mass, onset_C=t["onset_C"], peak_C=t["peak_C"],
               dH=t["enthalpy_J_per_g"], tg_C=t["tg_mid_C"], T_start_C=float(curve["T"][0]),
               xlim0=c["xlim"][0], xlim1=c["xlim"][1], ylim0=c["ylim"][0], ylim1=c["ylim"][1],
               ax_left=c["pos"][0], ax_bottom=c["pos"][1], ax_w=c["pos"][2], ax_h=c["pos"][3],
               W=c["size"][0], H=c["size"][1], y_offset_text=c["y_offset_text"],
               x_step=c["x_step"], y_step=c["y_step"])
    return row, curve


# ---------------------------------------------------------------- test mutators, numbers 9001 and up

def _draw_float(scene, m):
    m.draw("x")
    m.draw("x")


def _draw_int(scene, m):
    m.draw("k")


def _set_counts(scene, m):
    for c in scene.curves:
        c.count = m.draw("k")


def _set_curves(scene, m):
    scene.n_curves = m.draw("k")


def _labels(scene, m):
    def fill(scene, c):
        c.extra["t_curve"] = f"curve {c.index}"
        for ev in c.drawn_events:
            ev.extra["t_event"] = ev.index
    scene.extra["t_plot"] = "plot"
    scene.on("curve_built", fill)


def _per_event(scene, m):
    def drawn(scene, curve, ev, j):
        assert ev.rng is not None and ev.drawn == (curve.count > 0) and j == ev.index
        m.draw("v", into=ev)
    scene.on("event_drawn", drawn)


def _probe(scene, m):
    """A figure size that is not whole at 150 dpi, and a magenta ellipse at each peak top, centered in plot units as
    the core computes the point; its expected pixel is kept in scene.info."""
    scene.spec.figsize = (7.0066, 4.5066)

    def mark(scene, fig, axes):
        ax = axes["main"]
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        dpi = scene.spec.dpi
        size = tuple(int(v + 1e-8) for v in fig.get_size_inches() * dpi)
        scene.info["probes"] = []
        for c in scene.curves:
            for ev in c.drawn_events:
                if ev.is_step:
                    continue
                x = scene.units.x(ev.truth["peak_C"])
                y = float(np.interp(ev.truth["peak_C"], c.T, c.y_map(c.clean)))
                ax.add_patch(Ellipse((x, y), 0.03 * (x1 - x0), 0.06 * (y1 - y0), color="#ff00ff", lw=0, snap=False,
                                     zorder=10, clip_on=False))
                scene.info["probes"].append(to_pixels(fig, ax, (x, y), dpi, size)[0].tolist())
    scene.on("draw_final", mark)


def _decor(scene, m):
    """A decoration line (curve None) first, then a second line of curve 0 in another color."""
    c = scene.curves[0]
    scene.spec.lines.insert(0, LineSpec(None, c.x[:2], c.y[:2], {"color": "#00ff00"}))
    scene.spec.lines.append(LineSpec(0, c.x[:10], c.y[:10], {"color": "#ff00ff"}))
    scene.on("draw_curves", lambda scene, fig, axes: scene.info.update(color_at_draw=c.color))


def _y_map(scene, m):
    for c in scene.curves:
        c.y_map = (lambda old: lambda v: old(v) * 2 + 1)(c.y_map)


def _rate(scene, m):
    for c in scene.curves:
        c.rate_K_per_min = 20.0


def _grid(scene, m):
    for c in scene.curves:
        c.T = np.linspace(c.T[0], c.T[-1], 271)  # about 0.37 K apart


def _late(scene, m):
    scene.on("event_drawn", lambda *a: None)


def _direction(scene, m):
    scene.curves[-1].direction = "cooling"


def _placement(scene, m):
    value = m.draw("name")
    scene.rules.place_vertically = lambda scene: None if value == "none" else value


def _truth(scene, m):
    scene.on("truth", lambda scene, curve, ev, truth: truth.update(dH=1.0) if truth["dH"] else None)


def _fail(scene, m):
    if scene.seed == 7:
        raise PlotFailed("this plot cannot be made")


def _fail_all(scene, m):
    raise PlotFailed("no plot can be made")


def _bug(scene, m):
    if scene.seed == 6:
        raise ZeroDivisionError("a bug in a mutator")


def _draw_error(scene, m):
    def boom(scene, fig, axes):
        raise RuntimeError("drawing failed")
    scene.on("draw_curves", boom)


def _collide(scene, m):
    def fill(scene, c):
        c.extra["t_both"] = 1
        for ev in c.drawn_events:
            ev.extra["t_both"] = 2
    scene.on("curve_built", fill)


def _title_box(scene, m):
    """The title's box in figure fractions, after tight_layout, in scene.info."""
    def box(scene, fig, axes):
        ext = axes["main"].title.get_window_extent(fig.canvas.get_renderer())
        scene.info["title_box"] = fig.transFigure.inverted().transform(ext.get_points()).ravel().tolist()
    scene.on("draw_final", box)


def _wide_alone(scene, m):
    """Triples every event's width and asks the core to place a lone event as several are."""
    scene.rules.place_lone_event = True
    scene.on("event_drawn", lambda scene, curve, ev, j: ev.p.update(width_K=ev.p["width_K"] * 3))


def _mirror(scene, m):
    """Stretches each peak by 1.3 and mirrors it, through wrap_shape with the matching reach maps."""
    def drawn(scene, curve, ev, j):
        if ev.is_step:
            return
        old = ev.shape
        ev.wrap_shape(lambda T, e: old(e.center + (T - e.center) / 1.3, e), lambda lr: (lr[0] * 1.3, lr[1] * 1.3))
        stretched = ev.shape
        ev.wrap_shape(lambda T, e: stretched(2 * e.center - T, e), lambda lr: (lr[1], lr[0]))
    scene.on("event_drawn", drawn)


def _units(scene, m):
    """Plots in arbitrary units, as a later mutator could draw them."""
    scene.units.y_unit = "a.u."


def _texts(scene, m):
    """Places texts with the core helpers and styles two groups; what a test checks goes to scene.info."""
    from dscgen.draw import event_plot_points
    from dscgen.event_texts import fit_labels
    from dscgen.texts import event_side, free_corner, text_at_curve, text_beside_event, text_in_corner
    scene.texts.style("axis labels", fontsize=13, fontweight="bold")
    scene.texts.style("tick numbers", fontsize=6)

    def place(scene, fig, axes):
        corner = free_corner(scene, m.rng)
        scene.info["corner"] = corner
        text_in_corner(scene, "first", corner)
        text_in_corner(scene, "second", corner)
        c = scene.curves[0]
        rotation = m.draw("rotation")
        for ev in c.drawn_events:
            text_beside_event(scene, c, ev, "a" if rotation == 0 else "first text", rotation=rotation)
            text_beside_event(scene, c, ev, "b" if rotation == 0 else "second", rotation=rotation)
        text_at_curve(scene, c, "name", "start")
        fit_labels(scene, scene.texts.artists("event texts"))
        scene.on("draw_final", measure)

    def measure(scene, fig, axes):
        to_frac = fig.transFigure.inverted().transform
        c = scene.curves[0]
        ax = axes[c.axes_name]
        scene.info["corner_boxes"] = {a.get_text(): box for a, box in scene.texts.boxes("corner texts", fig)}
        scene.info["event_boxes"] = [box for _, box in scene.texts.boxes("event texts", fig)]
        anchors = []
        for ev in c.drawn_events:
            kind = "tg" if ev.is_step else "peak"
            xy = to_frac(ax.transData.transform(event_plot_points(scene, c, ev)[kind])).tolist()
            anchors.append((xy, event_side(scene, c, ev), ev.is_step))
        scene.info["anchors"] = anchors
        scene.info["start"] = to_frac(ax.transData.transform((c.x[0], c.y[0]))).tolist()
        scene.info["name_box"] = scene.texts.boxes("curve names", fig)[-1][1]
        scene.info["axes_box"] = tuple(float(v) for v in ax.get_position().extents)
        scene.info["labels"] = [(t.get_fontsize(), t.get_fontweight()) for t in scene.texts.artists("axis labels")]
        scene.info["ticks"] = sorted({t.get_fontsize() for t in scene.texts.artists("tick numbers") if t.get_text()})
        texts = scene.texts
        scene.info["owners"] = {
            "events": [texts.owner(a) for a in texts.artists("event texts")],
            "per_event": [[a.get_text() for a in texts.artists("event texts", curve=c, event=ev)] for ev in c.drawn_events],
            "name": [texts.owner(a) for a in texts.artists("curve names", curve=0)],
            "corner": [texts.owner(a) for a in texts.artists("corner texts")]}
    scene.on("draw_curves", place)


EXO_VARIANTS = ("label-arrow", "under", "inside", "along", "above", "nowhere", "direct")


def _exo(scene, m):
    """Sets the exo note's fields as the option says; "direct" writes the label's exo text itself."""
    variant = m.draw("variant")
    note = scene.spec.exo
    if variant == "label-arrow":
        note.form, note.side = "thin arrow", "both"
    elif variant == "direct":
        scene.spec.ylabel.exo = "EXO ->"
    else:
        note.place = variant

    def keep(scene, fig, axes):
        scene.info["ylabel"] = axes["main"].get_ylabel()
        scene.info["other"] = [(t.get_text(), t.get_rotation()) for t in scene.texts.artists("other")]
    scene.on("draw_final", keep)


def _numbers(scene, m):
    """Ticks: the unit after the last x number, decimal comma; the tick texts go to scene.info."""
    from dscgen.numbers import unit_after_last
    scene.spec.ticks["x"].texts.append(unit_after_last("K"))
    scene.spec.numbers.decimal_comma = True

    def keep(scene, fig, axes):
        ax = axes["main"]
        lo, hi = sorted(ax.get_xlim())
        scene.info["x"] = [(t.get_text(), t.get_position()[0]) for t in ax.get_xticklabels()]
        scene.info["x_view"] = (lo, hi)
        scene.info["y"] = [(t.get_text(), t.get_position()[1]) for t in ax.get_yticklabels()]
        scene.info["number"] = scene.number(-2.345, 2)
    scene.on("draw_final", keep)


def _limits(scene, m):
    """No margin left, 0.2 right; the top cut at the middle of the data, bottom margin 0.1."""
    lim = scene.spec.limits
    lim["x"].margins = (0.0, 0.2)
    ys = np.concatenate([c.y for c in scene.curves])
    middle = (np.nanmin(ys) + np.nanmax(ys)) / 2
    lim["y"].margins, lim["y"].limits, lim["y"].cut = (0.1, 0.0), (None, middle), ("high",)
    scene.info["middle"] = float(middle)


def _names(scene, m):
    """Moves the curve names to the place the option says; what was drawn goes to scene.info."""
    scene.spec.names = m.draw("place")

    def keep(scene, fig, axes):
        legend = next((a.get_legend() for a in axes.values() if a.get_legend() is not None), None)
        scene.info["legend"] = legend is not None
        scene.info["legend_texts"] = [t.get_text() for t in legend.get_texts()] if legend is not None else []
        scene.info["texts"] = [t.get_text() for t in scene.texts.artists("curve names") if legend is None]
        scene.info["owners"] = [scene.texts.owner(t)[0] for t in scene.texts.artists("curve names")]
        scene.info["name_boxes"] = [box for _, box in scene.texts.boxes("curve names", fig)] if legend is None else []
        scene.info["axes_box"] = tuple(float(v) for v in axes["main"].get_position().extents)
        scene.info["offsets"] = [float(t.xyann[1]) for t in scene.texts.artists("curve names")] if legend is None else []
    scene.on("draw_final", keep)


def _rotate(scene, m):
    """Turns the image 3 degrees and adds a caption band under it."""
    from dscgen.image import rotation
    matrix, size = rotation(scene.image.size, 3)
    scene.image.affine(matrix, size)
    scene.image.text_band("bottom", 40, "Figure 1. A DSC curve.")


def _step(name):
    def apply(scene, m):
        scene.info.setdefault("steps", []).append(name)
    return apply


def _branch(scene, m):
    """A cooling branch on every curve, with copies of its drawn events, lifted by half the curve's highest event."""
    from dscgen.scene import Event

    def add(scene):
        for c in scene.curves:
            events = [Event(dict(ev.p)) for ev in c.drawn_events]
            b = c.add_branch("cooling", events)
            lift = c.highest.height / 2
            b.y_map = (lambda c, lift: lambda v: c.y_map(v + lift))(c, lift)
    scene.on("events_placed", add)


def _right_axis(scene, m):
    """The last curve on a right axis (twinx of the main axes), its numbers times 10 so its own limits differ."""
    c = scene.curves[-1]
    c.y_map = (lambda old: lambda v: old(v) * 10)(c.y_map)
    scene.on("layout_done", lambda scene: setattr(scene.spec.lines[c.index], "axes", "right"))
    scene.on("draw_axes", lambda scene, fig, axes: scene.register_axes("right", axes["main"].twinx()))


def _strips(scene, m):
    """Two strips one under the other, the second a panel of its own; the last curve in the lower strip."""
    import matplotlib.pyplot as plt

    def make(spec):
        fig, (top, bottom) = plt.subplots(2, 1, figsize=spec.figsize, sharex=True)
        return fig, {"main": top, "lower": bottom}
    scene.spec.make_figure = make
    scene.spec.axes_meta["lower"] = {"panel": 1, "rows": True}
    scene.spec.lines[len(scene.curves) - 1].axes = "lower"


def _inset(scene, m):
    """An inset in the upper right with a copy of curve 0, a corner text in it, and the tick numbers styled; what a
    test checks goes to scene.info."""
    from dscgen.draw import LineSpec
    from dscgen.texts import text_in_corner
    scene.texts.style("tick numbers", fontsize=5)

    def add(scene, fig, axes):
        scene.add_inset("inset", (0.6, 0.6, 0.35, 0.35))
        c = scene.curves[0]
        scene.spec.lines.append(LineSpec(None, c.x, c.y, {"color": "gray"}, axes="inset"))

    def note(scene, fig, axes):
        text_in_corner(scene, "zoom", "upper left", axes="inset")

    def keep(scene, fig, axes):
        scene.info["inset_ticks"] = {t.get_fontsize() for t in axes["inset"].get_yticklabels() if t.get_text()}
    scene.on("draw_axes", add)
    scene.on("draw_labels", note)
    scene.on("draw_final", keep)


def _rates(scene, m):
    """A heating rate of its own for each curve: 5, 10, 15, ... K/min."""
    for c in scene.curves:
        c.rate_K_per_min = 5.0 * (c.index + 1)


def _noise_sd(scene, m):
    """Noise 0.1 of each curve's highest event, set at the curve stage as a noise item would."""
    for c in scene.curves:
        c.noise_sd = 0.1 * c.highest.height


def _bump(scene, m):
    """A curve part tied to each step, as item 10 makes one: its size drawn with the step, the step's reach extended
    to the right by the part, and the part added to the baseline once the curve is prepared."""
    def drawn(scene, curve, ev, j):
        if not ev.is_step:
            return
        size = m.draw("size", into=ev)
        old = ev.reach
        ev.reach = lambda span, level: (old(span, level)[0], old(span, level)[1] + 3 * ev.p["width_K"])
        ev.info["bump"] = size

    def prepared(scene, c):
        for ev in c.drawn_events:
            if ev.is_step:
                h, w, at = ev.info["bump"] * ev.height, ev.p["width_K"], lambda e=ev: e.center + 1.5 * e.p["width_K"]
                c.baseline_parts.append(lambda T, h=h, w=w, at=at: h * np.exp(-0.5 * ((T - at()) / (w / 2)) ** 2))
    scene.on("event_drawn", drawn)
    scene.on("curve_prepared", prepared)


def _late_start(scene, m):
    """Each curve recorded from 10 K after the window's start, at the curve stage."""
    for c in scene.curves:
        c.T = c.T[c.T >= c.T[0] + 10]


def _twin_diagonals(scene, m):
    """Magenta diagonals on the right axis (test-right-axis), crossing every corner a legend may take; the legend box
    (figure fractions) and the name of the legend's axes go to scene.info."""
    def draw(scene, fig, axes):
        for ys in ((0, 1), (1, 0)):
            axes["right"].plot((0, 1), ys, transform=axes["right"].transAxes, color="#ff00ff", lw=3)

    def keep(scene, fig, axes):
        legend = next((a.get_legend() for a in axes.values() if a.get_legend() is not None), None)
        to_frac = fig.transFigure.inverted().transform
        scene.info["legend_box"] = None if legend is None else to_frac(legend.get_window_extent().get_points()).tolist()
        scene.info["legend_on"] = None if legend is None else next(k for k, a in axes.items() if a is legend.axes)
    scene.on("draw_curves", draw)
    scene.on("draw_final", keep)


def _panels(scene, m):
    """The figure's grid of panels, rows by columns as the options say."""
    scene.grid = (m.draw("rows"), m.draw("cols"))


def _tick_size(scene, m):
    """A size of the tick numbers; the size drawn and the sizes on the panel's axes go to scene.info."""
    scene.info["size"] = size = m.draw("size")
    scene.texts.style("tick numbers", fontsize=size)

    def keep(scene, fig, axes):
        ticks = scene.texts.artists("tick numbers")
        scene.info["drawn_sizes"] = sorted({t.get_fontsize() for t in ticks if t.get_text()})
    scene.on("draw_final", keep)


def _panel_fails(scene, m):
    """Panels after the first cannot be made on their first `tries` streams."""
    if scene.panel and scene.attempt < m.draw("tries"):
        raise PlotFailed(f"panel {scene.panel} on try {scene.attempt}")


def _image_column(scene, m):
    scene.extra["t_image"] = scene.image.size[0]


def _corner_by_legend(scene, m):
    """Two texts in the legend's corner, placed before the legend (draw_axes) or after it (draw_curves), as the option
    says; the corner, the legend box and the texts' boxes (figure fractions) go to scene.info."""
    from dscgen.texts import text_in_corner

    def place(scene, fig, axes):
        loc = scene.spec.legend["loc"] if scene.spec.legend else None
        corner = loc if loc in ("upper left", "upper right", "lower left", "lower right") else "upper left"
        scene.info["corner"] = corner
        text_in_corner(scene, "(a)", corner)
        text_in_corner(scene, "second", corner)

    def keep(scene, fig, axes):
        legend = next((a.get_legend() for a in axes.values() if a.get_legend() is not None), None)
        to_frac = fig.transFigure.inverted().transform
        box = None if legend is None else to_frac(legend.get_window_extent().get_points()).ravel().tolist()
        scene.info["legend_box"] = box
        scene.info["corner_boxes"] = [box for _, box in scene.texts.boxes("corner texts", fig)]
        scene.info["axes_box"] = list(axes["main"].get_position().extents)
    scene.on(m.draw("when"), place)
    scene.on("draw_final", keep)


def _legend_on_event(scene, m):
    """The legend, when there is one, centered on the top (peak or Tg) of curve 0's first drawn event."""
    from dscgen.draw import event_plot_points

    def anchor(scene, fig, axes):
        if scene.spec.legend:
            c = scene.curves[0]
            ev = c.drawn_events[0]
            xy = event_plot_points(scene, c, ev)["tg" if ev.is_step else "peak"]
            scene.spec.legend = {**scene.spec.legend, "loc": "center", "bbox_to_anchor": xy,
                                 "bbox_transform": axes["main"].transData}
            scene.info["under_legend"] = ("tg" if ev.is_step else "peak", 0, 0)
    scene.on("draw_axes", anchor)


def _cover(scene, m):
    """A registered text over the top (peak or Tg) of curve 0's first drawn event."""
    from dscgen.draw import event_plot_points

    def place(scene, fig, axes):
        c = scene.curves[0]
        ev = c.drawn_events[0]
        xy = event_plot_points(scene, c, ev)["tg" if ev.is_step else "peak"]
        scene.texts.add("other", axes[c.axes_name].annotate("COVER", xy=xy, ha="center", va="center", fontsize=20))
        scene.info["covered"] = ("tg" if ev.is_step else "peak", 0, 0)
    scene.on("draw_curves", place)


def _invert_x(scene, m):
    scene.spec.limits["x"].inverted = True


def _printed(scene, m):
    """Printed numbers changed through y_map, as the option says: plus 100, or the other sign with the axis inverted."""
    how = m.draw("how")
    for c in scene.curves:
        c.y_map = (lambda old: (lambda v: old(v) + 100) if how == "offset" else (lambda v: -old(v)))(c.y_map)
    if how == "sign":
        scene.spec.limits["y"].inverted = True


def _shape(scene, m):
    def drawn(scene, curve, ev, j):
        old = ev.shape
        ev.shape = lambda T, e: old(T, e) ** 2
        ev.sign = -ev.sign
    scene.on("event_drawn", drawn)


TEST_MUTATORS = [
    Mutator(9001, "test-float", "draw", {"x": FloatRange(lo=0, hi=1, hi_open=True)}, _draw_float),
    Mutator(9002, "test-int", "image", {"k": IntRange(lo=1, hi=100)}, _draw_int,
            warn=lambda settings, cfg: [f"k up to {settings['k'][1]}"] if settings["k"][1] > 90 else []),
    Mutator(9003, "test-events", "events", {"k": IntRange(lo=0)}, _set_counts),
    Mutator(9004, "test-curves", "plot", {"k": IntRange(lo=1)}, _set_curves),
    Mutator(9005, "test-labels", "curve", {}, _labels, columns=("t_plot", "t_curve", "t_event")),
    Mutator(9006, "test-per-event", "events", {"v": FloatRange(lo=0, hi=1)}, _per_event),
    Mutator(9007, "test-probe", "layout", {}, _probe),
    Mutator(9008, "test-decor", "draw", {}, _decor),
    Mutator(9009, "test-y-map", "layout", {}, _y_map),
    Mutator(9010, "test-rate", "curve", {}, _rate),
    Mutator(9011, "test-grid", "curve", {}, _grid),
    Mutator(9012, "test-late", "curve", {}, _late),
    Mutator(9013, "test-direction", "curve", {}, _direction),
    Mutator(9014, "test-placement", "layout", {"name": Choice(("custom", "none"))}, _placement),
    Mutator(9015, "test-truth", "curve", {}, _truth),
    Mutator(9016, "test-words", "draw", {"word": Choice(("no", "off", "on", "010"))}, lambda scene, m: m.draw("word")),
    Mutator(9017, "test-fail", "plot", {}, _fail),
    Mutator(9018, "test-shape", "events", {}, _shape),
    Mutator(9019, "test-wide-alone", "events", {}, _wide_alone),
    Mutator(9020, "test-fail-all", "plot", {}, _fail_all),
    Mutator(9021, "test-bug", "plot", {}, _bug),
    Mutator(9022, "test-draw-error", "draw", {}, _draw_error),
    Mutator(9023, "test-collide", "curve", {}, _collide, columns=("t_both",)),
    Mutator(9024, "test-title-box", "draw", {}, _title_box),
    Mutator(9025, "test-mirror", "events", {}, _mirror),
    Mutator(9026, "test-units", "layout", {}, _units),
    Mutator(9027, "test-texts", "draw", {"rotation": Choice((0, 90))}, _texts),
    Mutator(9028, "test-exo", "draw", {"variant": Choice(EXO_VARIANTS)}, _exo),
    Mutator(9029, "test-numbers", "draw", {}, _numbers),
    Mutator(9030, "test-limits", "draw", {}, _limits),
    Mutator(9031, "test-names", "layout", {"place": Choice(("legend", "none", "start", "end", "custom"))}, _names),
    Mutator(9032, "test-rotate", "image", {}, _rotate, image_step="geometry"),
    Mutator(9033, "test-step-specks", "image", {}, _step("specks"), image_step="specks"),
    Mutator(9034, "test-step-page", "image", {}, _step("margins"), image_step="margins"),
    Mutator(9044, "test-step-caption", "image", {}, _step("caption"), image_step="caption"),
    Mutator(9035, "test-branch", "events", {}, _branch),
    Mutator(9036, "test-right-axis", "layout", {}, _right_axis),
    Mutator(9037, "test-strips", "draw", {}, _strips),
    Mutator(9038, "test-inset", "draw", {}, _inset),
    Mutator(9039, "test-rates", "curve", {}, _rates),
    Mutator(9040, "test-noise-sd", "curve", {}, _noise_sd),
    Mutator(9041, "test-bump", "events", {"size": FloatRange(lo=0)}, _bump),
    Mutator(9042, "test-late-start", "curve", {}, _late_start),
    Mutator(9043, "test-printed", "layout", {"how": Choice(("offset", "sign"))}, _printed),
    Mutator(9045, "test-invert-x", "layout", {}, _invert_x),
    Mutator(9046, "test-twin-diagonals", "draw", {}, _twin_diagonals),
    Mutator(9047, "test-panels", "plot", {"rows": IntRange(lo=1), "cols": IntRange(lo=1)}, _panels, shared=True),
    Mutator(9048, "test-shared-size", "draw", {"size": IntRange(lo=4, hi=20)}, _tick_size, shared=True),
    Mutator(9051, "test-own-size", "draw", {"size": IntRange(lo=4, hi=20)}, _tick_size),
    Mutator(9053, "test-cover", "draw", {}, _cover),
    Mutator(9054, "test-legend-on-event", "draw", {}, _legend_on_event),
    Mutator(9052, "test-corner-legend", "draw", {"when": Choice(("draw_axes", "draw_curves"))}, _corner_by_legend),
    Mutator(9049, "test-panel-fails", "events", {"tries": IntRange(lo=0)}, _panel_fails),
    Mutator(9050, "test-image-column", "image", {}, _image_column, columns=("t_image",)),
]
TEST_DEFAULTS = {"test-float": {"x": [0.2, 0.7]}, "test-int": {"k": [1, 50]}, "test-events": {"k": [1, 3]},
                 "test-curves": {"k": [1, 3]}, "test-per-event": {"v": [0, 1]}, "test-placement": {"name": ["custom"]},
                 "test-words": {"word": ["no", "off", "on", "010"]}, "test-exo": {"variant": ["direct"]},
                 "test-names": {"place": ["start"]}, "test-bump": {"size": [0.5, 0.5]},
                 "test-printed": {"how": ["offset"]}, "test-texts": {"rotation": [0]},
                 "test-panels": {"rows": [2, 2], "cols": [2, 2]}, "test-shared-size": {"size": [5, 15]},
                 "test-own-size": {"size": [5, 15]}, "test-corner-legend": {"when": ["draw_curves"]},
                 "test-panel-fails": {"tries": [2, 2]}}


@contextlib.contextmanager
def with_test_mutators():
    """The protocol, then the test mutators registered and added to it, all off."""
    cfg = load()
    for m in TEST_MUTATORS:
        MUTATORS[m.key] = m
    try:
        yield cfg.update({"mutators": {m.key: {"on": False, "p": 1, **TEST_DEFAULTS.get(m.key, {})}
                                       for m in TEST_MUTATORS}})
    finally:
        for m in TEST_MUTATORS:
            MUTATORS.pop(m.key, None)


def ink(img):
    """1 - min(R, G, B) in 0..1, as cnn_reader/common.load_ink: high on any dark or saturated line."""
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    return 1 - a.min(axis=2) / 255
