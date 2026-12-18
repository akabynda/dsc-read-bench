"""The drawing spec and the renderer. With every mutator off the renderer makes the same matplotlib calls as render.draw,
in the same order, and saves at 150 dpi; with several curves it draws as cnn_reader/gen_multi.draw.

After saving it records, in pixels of the saved image, the corners of the axes box and the points of every drawn event.
Pixel coordinates are continuous, origin at the top-left corner of the image, x to the right, y down: the pixel in
column c and row r covers [c, c + 1) × [r, r + 1).
"""
import io
import re
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_hex
from matplotlib.ticker import FixedLocator
from matplotlib.transforms import Bbox
from PIL import Image

from . import boundaries, numbers
from .layout_quality import check_layout, measure_layout
from .scene import PlotFailed


@dataclass
class Label:
    """An axis label in parts: name, unit and the exo note, put together by text()."""
    name: str | None
    unit: str | None = None
    exo: str | None = None
    template: str = "{name} ({unit})"     # name with unit
    exo_template: str = "{text}, {exo}"   # what goes before the exo note
    override: str | None = None           # the whole text, if set
    rotation: float | None = None         # degrees; None: matplotlib's (0 for x, 90 for y)

    def text(self):
        if self.override is not None:
            return self.override
        if self.name and self.unit:
            text = self.template.format(name=self.name, unit=self.unit)
        else:
            text = self.name or ""
        if self.exo:
            text = self.exo_template.format(text=text, exo=self.exo) if text else self.exo
        return text


EXO_SIDES = ("exo", "endo", "both")
EXO_FORMS = ("word", "thin arrow", "hollow arrow", "sign")
EXO_PLACES = ("label", "inside", "along", "under", "above", "nowhere")
# Marks for "up" and "down" on the plot, by form and by the way the text runs: 0 horizontal, 90 bottom to top (a
# rotated y label), 270 top to bottom. A glyph turns with its text, so in a label read bottom to top up is "→".
EXO_GLYPHS = {"thin arrow": {0: ("↑", "↓"), 90: ("→", "←"), 270: ("←", "→")},
              "hollow arrow": {0: ("⇧", "⇩"), 90: ("⇨", "⇦"), 270: ("⇦", "⇨")},
              "sign": {0: ("^", "v"), 90: (">", "<"), 270: ("<", ">")}}


def text_turn(rotation):
    """0, 90 or 270: the way a text at this rotation runs, to the nearest quarter turn (180 counts as 0)."""
    q = int(round((rotation or 0) / 90)) % 4
    return {0: 0, 1: 90, 2: 0, 3: 270}[q]


def fit_y_label(label):
    """Align a y label at its start, middle or end for its rotation, clear of the tick numbers."""
    i = round(label.get_position()[1] * 2)
    turn = text_turn(label.get_rotation())
    if turn == 90:
        label.set_horizontalalignment(("left", "center", "right")[i])
        label.set_verticalalignment("bottom")
    elif turn == 270:
        label.set_horizontalalignment(("right", "center", "left")[i])
        label.set_verticalalignment("top")
    else:
        label.set_horizontalalignment("right")
        label.set_verticalalignment(("bottom", "center", "top")[i])


def add_decoration(ax, artist):
    """Add an artist without feeding autoscaling or layout. Its transform and clipping are the caller's choice."""
    artist.set_in_layout(False)
    return ax.add_artist(artist)


@dataclass
class ExoNote:
    """Which way heat goes on the plot, from fields. The default, side "exo", form "word", place "label", gives the base
    label's ", exo up" (or "exo down").
    side: "exo", "endo" or "both" ("exo up, endo down": the same meaning); words: spelling of each side's word; form:
    "word" (up/down), "thin arrow", "hollow arrow" or "sign"; with_word: arrow forms keep the word, else one mark
    pointing where heat is given off; place: "label" (in the y label), "inside" (a corner of the axes, `corner` or the
    first free one), "along" (inside the axes along the y axis, from its top), "under" (under the x axis, at its right),
    "above" (above the top of the y axis) or "nowhere"."""
    exo_up: bool
    side: str = "exo"
    words: dict = field(default_factory=lambda: {"exo": "exo", "endo": "endo"})
    form: str = "word"
    with_word: bool = True
    place: str = "label"
    corner: str | None = None
    separator: str = ", "
    label_text: str | None = None  # the y label's exo text as the core set it: a different one there is kept

    def text(self, rotation=0):
        """The note for a text at this rotation (degrees)."""
        for value, allowed in ((self.side, EXO_SIDES), (self.form, EXO_FORMS), (self.place, EXO_PLACES)):
            if value not in allowed:
                raise ValueError(f"exo note: {value!r} is not one of {allowed}")

        def mark(up):
            if self.form == "word":
                return "up" if up else "down"
            return EXO_GLYPHS[self.form][text_turn(rotation)][0 if up else 1]

        if self.form != "word" and not self.with_word:
            return mark(self.exo_up)
        sides = ("exo", "endo") if self.side == "both" else (self.side,)
        return self.separator.join(f"{self.words[side]} {mark(self.exo_up == (side == 'exo'))}" for side in sides)


def draw_exo_note(scene, fig, ax):
    """The exo note where its place says, when it is not in the label: a text in the group "other"."""
    from .texts import CORNERS, taken_corners, text_in_corner
    note = scene.spec.exo
    if note is None or note.place in ("label", "nowhere"):
        return None
    if note.place == "inside":
        corner = note.corner or next((c for c in CORNERS if c not in taken_corners(scene)), CORNERS[0])
        return text_in_corner(scene, note.text(0), corner, group="other")
    where = {"along": dict(xy=(0, 1), xytext=(4, -4), ha="left", va="top", rotation=90),
             "under": dict(xy=(1, 0), xytext=(0, -30), ha="right", va="top", rotation=0),
             "above": dict(xy=(0, 1), xytext=(0, 4), ha="center", va="bottom", rotation=0)}[note.place]
    artist = ax.annotate(note.text(where["rotation"]), xycoords="axes fraction", textcoords="offset points",
                         annotation_clip=False, **where)
    return scene.texts.add("other", artist)


@dataclass
class Title:
    """The default title, from fields: sample masses and heating rates of the curves, in curve order, and their
    directions of recording. One curve gives the base title, "Sample mass 5.2 mg, heating rate 10 K/min"; several
    give all masses ("Sample mass 5.2, 7.1 mg, ..."), one rate if all are equal or all rates in order, and "heating",
    "cooling" or "heating/cooling". The numbers are written in the plot's number style (text(numbers), from
    spec.numbers): masses as str() writes them, rates with "g"; with a decimal comma the lists are separated by "; "
    ("Sample mass 5,2; 7,1 mg")."""
    masses: list               # mg, per curve
    rates: list                # K/min, per curve
    directions: list           # "heating" or "cooling", per curve
    template: str = "Sample mass {masses} mg, {direction} rate {rates} K/min"
    wrap: bool = False         # break into lines that fit the figure's width; set when the plot has several curves
    override: str | None = None  # the whole text, if set

    def fields(self, numbers=None):
        from .numbers import NumberStyle
        style = numbers if numbers is not None else NumberStyle()
        rates = self.rates if len(set(self.rates)) > 1 else self.rates[:1]
        kinds = [d for d in ("heating", "cooling") if d in self.directions]
        sep = style.list_separator
        return {"masses": sep.join(style.format(m) for m in self.masses),
                "rates": sep.join(style.format(r, "g") for r in rates), "direction": "/".join(kinds)}

    def text(self, numbers=None):
        """The title, its numbers in the style numbers (a NumberStyle; the default style if None)."""
        return self.override if self.override is not None else self.template.format(**self.fields(numbers))


WRAP_WIDTH = 0.85  # share of the figure's width a wrapped title may take: it is centered on the axes, not the figure


def wrap_title(title, width_of, max_width):
    """Break a title after a comma or a semicolon followed by a space into lines no wider than max_width;
    width_of(text) measures a candidate line, without the separator it would end on."""
    lines, line = [], None
    for part in re.split(r"(?<=[,;]) ", title):
        candidate = part if line is None else f"{line} {part}"
        if line is not None and width_of(candidate.rstrip(",;")) > max_width:
            lines.append(line)
            candidate = part
        line = candidate
    return "\n".join(lines + [line])


@dataclass
class AxisLimits:
    """The limits of one axis of the main axes, as data. margins: shares of the drawn data's range added below and
    above it (matplotlib's 0.05 each); limits: explicit (low, high) in plot units, None for "from the data and the
    margin"; cut: the sides, "low" and "high", whose limit cuts into the drawn data, kept in the per-plot record;
    inverted: the axis runs the other way (numbers growing down or to the left), for a sign change of the printed
    numbers through y_map that keeps the drawing's look. Left as they are, matplotlib scales the axis itself; changed,
    the renderer sets resolve() of the drawn data."""
    margins: tuple = (0.05, 0.05)
    limits: tuple = (None, None)
    cut: tuple = ()
    inverted: bool = False

    def is_default(self):
        return tuple(self.margins) == (0.05, 0.05) and tuple(self.limits) == (None, None)

    def resolve(self, data_low, data_high):
        """(low, high) for data from data_low to data_high, as matplotlib's margins compute them."""
        span = data_high - data_low
        low = data_low - self.margins[0] * span if self.limits[0] is None else self.limits[0]
        high = data_high + self.margins[1] * span if self.limits[1] is None else self.limits[1]
        return low, high


NAME_PLACES = ("legend", "none", "start", "end", "custom")


def draw_names(scene, ax):
    """Curve names at their place (spec.names): "legend", in the legend when spec.legend is set (on legend_axes: the
    main axes or the last of its twins); "none"; "start" or "end", a text at each named curve's start or end of
    recording (group "curve names"); "custom", none drawn by the core, for a mutator that draws them itself."""
    from .texts import text_at_curve
    spec = scene.spec
    if spec.names not in NAME_PLACES:
        raise ValueError(f"unknown place of curve names {spec.names!r}; places are {NAME_PLACES}")
    if spec.names == "legend":
        if spec.legend is not None:
            handles, labels = legend_entries(scene)
            legend = legend_axes(scene, ax).legend(handles, labels, **spec.legend)
            # Matplotlib sizes the sample boxes at creation. Later font-size changes affect only the text.
            font_size = legend.prop.get_size_in_points()
            for sample in legend.get_lines():
                if sample.get_markersize() > font_size:
                    sample.set_markersize(font_size)
                if sample.get_linewidth() > font_size / 2:
                    sample.set_linewidth(font_size / 2)
            of = {id(h): line.curve for h, line in zip(scene.line_handles, spec.lines)}
            for text, h in zip(legend.get_texts(), handles):  # each name belongs to its line's curve
                scene.texts.own(text, of[id(h)])
    elif spec.names in ("start", "end"):
        for c in scene.curves:
            if c.name:
                text_at_curve(scene, c, c.name, spec.names, color="black")


def legend_axes(scene, ax):
    """The axes the legend of the main axes goes on: the main axes, or the last of its twins (axes of the drawing on
    the same box, such as a right axis, drawn after it at the same z-order), so no curve is drawn over the legend. Its
    place in the box is the same."""
    box = ax.get_position().bounds
    mine = [a for a in scene.axes.values() if a is not ax]
    twins = [a for a in ax.figure.axes if any(a is m for m in mine) and a.get_position().bounds == box]
    return twins[-1] if twins else ax


def legend_entries(scene):
    """(handles, labels) of every plotted line with a label, curve or decoration, on every axes, in the order of
    spec.lines: the legend of the main axes lists the curves drawn on other axes too."""
    handles = [h for h in scene.line_handles if not h.get_label().startswith("_")]
    return handles, [h.get_label() for h in handles]


@dataclass
class LineSpec:
    curve: int | None     # index of the curve it draws; None for a line that is not a curve (decoration)
    x: np.ndarray
    y: np.ndarray
    kw: dict              # keyword arguments of ax.plot
    axes: str = "main"    # name of the axes it is drawn on (scene.axes)
    color_of: int | None = None  # take the color of this curve's first line (a branch takes its curve's)
    branch: int = 0       # the branch of the curve it draws, 0 for the curve itself


@dataclass
class DrawSpec:
    figsize: tuple
    xlabel: Label
    ylabel: Label
    title: Title | None
    title_kw: dict = field(default_factory=dict)
    lines: list = field(default_factory=list)
    grid: dict | None = None          # keyword arguments of ax.grid, None for no grid call
    minorticks: bool = False
    tick_params: dict | None = None
    facecolor: str | None = None
    legend: dict | None = None        # keyword arguments of ax.legend, None for no legend
    dpi: int = 150
    rc: dict = field(default_factory=dict)  # matplotlib rcParams for the whole drawing
    corners_taken: set = field(default_factory=set)  # corners of the axes already holding a text block
    exo: ExoNote | None = None        # the exo note from fields; the core sets it at the layout stage
    numbers: numbers.NumberStyle = field(default_factory=numbers.NumberStyle)  # style of every number on the plot
    ticks: dict = field(default_factory=lambda: {"x": numbers.TickChain(), "y": numbers.TickChain()})  # main axes
    limits: dict = field(default_factory=lambda: {"x": AxisLimits(), "y": AxisLimits()})  # main axes
    names: str = "legend"             # where curve names show: a place of NAME_PLACES
    make_figure: object = None        # f(spec) -> (fig, {name: axes}) with "main"; None: plt.subplots(figsize=...)
    axes_meta: dict = field(default_factory=dict)  # axes name -> {"panel": int, "rows": bool} for make_figure's axes
    labelpad: tuple | None = None     # x, y distances in points, applied after tight_layout with room to fit
    inspection: object = None        # optional geometry inspection in place of PNG output


def render(scene):
    """Draw scene.spec, save it as PNG bytes, record the axes geometry and the event points. Returns the bytes.
    A curve's color, line handle and axes are those of its first LineSpec, set right after the lines are plotted.
    The figure is closed whatever happens."""
    spec = scene.spec
    with plt.rc_context(spec.rc):
        if spec.make_figure is None:
            fig, ax = plt.subplots(figsize=spec.figsize)
            made = {"main": ax}
        else:
            fig, made = spec.make_figure(spec)
            ax = made["main"]
        try:
            _draw_panel(scene, spec, fig, ax, made)
            return _finish([scene], fig, spec.dpi)
        except PlotFailed:
            if spec.inspection is not None:
                spec.inspection.measure([scene], fig, spec.dpi)
            raise
        finally:
            plt.close(fig)
            scene.axes = {}


def render_panels(figure):
    """Draw the panels of a figure (figure.panels, panel 0 first) row by row into one figure of panel 0's figsize times
    (columns, rows), save it once, and record each panel's geometry and points. Each panel is drawn as render draws a
    plot, on its own cell; tight_layout, the draw_final hooks and the saving are the figure's. The figure is drawn
    under panel 0's spec.rc, each panel's artists also under its own. Returns the PNG bytes; closes the figure."""
    rows, cols = figure.grid
    scenes = figure.panels
    if any(s.spec.make_figure is not None for s in scenes):
        raise ValueError("a figure with panels draws each panel on its cell; spec.make_figure cannot be used with it")
    spec = figure.spec
    width, height = spec.figsize
    with plt.rc_context(spec.rc):
        fig = plt.figure(figsize=(width * cols, height * rows))
        try:
            for scene in scenes:
                with plt.rc_context(scene.spec.rc):
                    ax = fig.add_subplot(rows, cols, scene.panel + 1)
                    _draw_panel(scene, scene.spec, fig, ax, {"main": ax})
                if any(meta["panel"] for meta in scene.axes_meta.values()):
                    raise ValueError(f"panel {scene.panel}: in a figure with panels an axes' panel is that of its "
                                     f"panel; register the axes of a panel with panel=0")
            return _finish(scenes, fig, spec.dpi)
        except PlotFailed:
            if spec.inspection is not None:
                spec.inspection.measure([s for s in scenes if s.axes], fig, spec.dpi)
            raise
        finally:
            plt.close(fig)
            for scene in scenes:
                scene.axes = {}


def _draw_panel(scene, spec, fig, ax, made):
    """One scene's drawing on its axes, up to the draw_labels hooks and the text styles: everything before the
    figure's tight_layout."""
    scene.axes, scene.axes_meta = {}, {}
    for name, axes in made.items():
        meta = spec.axes_meta.get(name, {})
        scene.register_axes(name, axes, panel=meta.get("panel", 0), rows=meta.get("rows", True))
    scene.fire("draw_axes", fig, scene.axes)
    scene.close("draw_axes")
    handles = []
    seen = set()
    for line in spec.lines:
        kw = line.kw if line.color_of is None else {**line.kw, "color": scene.curves[line.color_of].color}
        handle = scene.axes[line.axes].plot(line.x, line.y, **kw)[0]
        handles.append(handle)
        if line.curve is not None and line.curve not in seen:
            seen.add(line.curve)
            c = scene.curves[line.curve]
            c.color, c.handle, c.axes_name = to_hex(handle.get_color()), handle, line.axes
        if line.curve is not None and line.branch:
            b = scene.curves[line.curve].branches[line.branch - 1]
            b.color, b.handle, b.axes_name = to_hex(handle.get_color()), handle, line.axes
    scene.line_handles = handles
    if spec.grid is not None:
        ax.grid(**spec.grid)
    if spec.minorticks:
        ax.minorticks_on()
    if spec.tick_params is not None:
        ax.tick_params(**spec.tick_params)
    if spec.facecolor is not None:
        ax.set_facecolor(spec.facecolor)
    draw_names(scene, ax)
    numbers.install(ax, spec.ticks, spec.numbers)
    scene.fire("draw_curves", fig, scene.axes)
    scene.close("draw_curves")
    apply_limits(ax, spec.limits)
    note = spec.exo
    if note is not None and spec.ylabel.exo == note.label_text:  # not replaced by a text of its own
        rotation = 90 if spec.ylabel.rotation is None else spec.ylabel.rotation
        spec.ylabel.exo = note.text(rotation) if note.place == "label" else None
    for label, setter in ((spec.xlabel, ax.set_xlabel), (spec.ylabel, ax.set_ylabel)):
        if label.rotation is None:
            setter(label.text())
        else:
            setter(label.text(), rotation=label.rotation)
    draw_exo_note(scene, fig, ax)
    if spec.title is not None:
        title = ax.set_title(spec.title.text(spec.numbers), **spec.title_kw)
        if spec.title.wrap:
            renderer = fig.canvas.get_renderer()

            def width_of(text):
                title.set_text(text)
                return title.get_window_extent(renderer).width

            cols = scene.panels[0].grid[1] if len(scene.panels) > 1 else 1  # a panel is a column's width
            title.set_text(wrap_title(spec.title.text(spec.numbers), width_of, WRAP_WIDTH * fig.bbox.width / cols))
        scene.title_text = title.get_text()
    scene.fire("draw_labels", fig, scene.axes)
    scene.close("draw_labels")
    scene.texts.apply_styles()


def _finish(scenes, fig, dpi):
    """The figure's tight_layout, then each scene's texts kept apart, draw_final hooks and text styles; the figure saved
    once; then each scene's axes geometry and event points on the saved image. Returns the PNG bytes."""
    from .names import fit_final_title
    from .readability import check_readability
    from .visibility import foreground
    fig.tight_layout()
    update_axes_locators(scenes, fig)
    place_axis_labels(scenes, fig)
    for scene in scenes:
        fit_final_title(scene, fig, dpi)
        scene.texts.separate(fig)
        scene.fire("draw_final", fig, scene.axes)
        scene.close("draw_final")
        scene.texts.apply_styles()
    inspection = scenes[0].spec.inspection
    if inspection is not None:
        inspection.before_readability(scenes)
    check_readability(scenes, fig, dpi)
    if inspection is not None:
        inspection.measure(scenes, fig, dpi)
        return
    if scenes[0].layout_warnings is not None:
        check_layout(scenes[0], list(measure_layout(scenes, fig, dpi)))
    buf = io.BytesIO()
    fig.savefig(buf, dpi=dpi, format="png")
    png = buf.getvalue()
    size = Image.open(io.BytesIO(png)).size
    for scene in scenes:
        scene.points = event_points(scene, fig, dpi, size)
    # savefig restores the layout DPI. Tick locators can depend on pixel spacing, and text
    # extents and label anchors must be measured at the DPI of the saved PNG.
    layout_dpi = fig.dpi
    try:
        fig.set_dpi(dpi)
        for scene in scenes:
            scene.geometry = capture(fig, scene.axes["main"], size)
            scene.geometry["axes"] = {name: {**axes_geometry(a), **scene.axes_meta[name]}
                                      for name, a in scene.axes.items()}
            scene.points = add_covers(scene, fig, dpi, size, scene.points)
        foreground(scenes, fig, size)
    finally:
        fig.set_dpi(layout_dpi)
    return png


def update_axes_locators(scenes, fig):
    """Refresh axes positioned relative to another axes after tight_layout, without drawing an unchanged base."""
    renderer = fig.canvas.get_renderer()
    for scene in scenes:
        for ax in scene.axes.values():
            locator = ax.get_axes_locator()
            if locator is not None:
                ax.apply_aspect(locator(ax, renderer))


def _label_positions(scenes, fig, pad):
    """Reserve missing space at the edges and between panels, sharing the cost across equal-size frames."""
    renderer = fig.canvas.get_renderer()
    boxes = [Bbox.union([ax.get_tightbbox(renderer) for ax in scene.axes.values() if ax.get_visible()])
             for scene in scenes]
    nrows, ncols = scenes[0].grid
    columns = [Bbox.union([b for s, b in zip(scenes, boxes) if s.panel % ncols == col]) for col in range(ncols)]
    # Bottom row first: positive shifts move higher rows up and later columns right.
    rows = [Bbox.union([b for s, b in zip(scenes, boxes) if s.panel // ncols == row])
            for row in reversed(range(nrows))]

    def shifts(groups, low, high, size):
        def missing(gap):
            return pad - gap if gap < pad - 0.5 else 0.0  # ignore subpixel differences at tight_layout's pad

        out = [missing(getattr(groups[0], low))]
        for a, b in zip(groups, groups[1:]):
            out.append(out[-1] + missing(getattr(b, low) - getattr(a, high)))
        shrink = (out[-1] + missing(size - getattr(groups[-1], high))) / len(groups)
        return [v - i * shrink for i, v in enumerate(out)], shrink

    width, height = fig.bbox.size
    xs, dw = shifts(columns, "x0", "x1", width)
    ys, dh = shifts(rows, "y0", "y1", height)
    positions = {}
    if dw == dh == 0:
        return positions
    for scene in scenes:
        dx, dy = xs[scene.panel % ncols], ys[nrows - 1 - scene.panel // ncols]
        for ax in scene.axes.values():
            if ax in fig.axes:  # child insets follow their parent's locator
                x, y, w, h = ax.get_position().bounds
                positions[ax] = (x + dx / width, y + dy / height, w - dw / width, h - dh / height)
    return positions


def _fit_label_panels(scenes, fig):
    """Remeasure centred texts after moving the axes. Try smaller gutters before rejecting a crowded figure."""
    original = {ax: ax.get_position().frozen() for ax in fig.axes}
    pinned = False
    for pad_pt in (10.8, 2):  # tight_layout's base padding, then a small clearance for raster rounding
        if pinned:
            for ax, pos in original.items():
                ax.set_position(pos)
            fig.canvas.draw()
        for _ in range(12):  # a centred label moves by half the correction to one edge
            positions = _label_positions(scenes, fig, pad_pt * fig.dpi / 72)
            if not positions:
                return
            if any(w <= 0 or h <= 0 for x, y, w, h in positions.values()):
                break
            if not pinned:
                # Automatic locators would otherwise change the scale's tick step when the frame shrinks.
                for scene in scenes:
                    for ax in scene.axes.values():
                        for axis in (ax.xaxis, ax.yaxis):
                            axis.set_major_locator(FixedLocator(axis.get_majorticklocs()))
                pinned = True
            for ax, pos in positions.items():
                ax.set_position(pos)
            fig.canvas.draw()
    raise PlotFailed("axis labels and panel contents do not fit on the fixed canvas")


def place_axis_labels(scenes, fig):
    """Apply explicit label distances together. Insets and label-anchored annotations follow the resized axes."""
    distances = any(scene.spec.labelpad is not None for scene in scenes)
    has_callbacks = any(scene._hooks["draw_layout"] for scene in scenes)
    for scene in scenes:
        if scene.spec.labelpad is not None:
            ax = scene.axes["main"]
            ax.xaxis.labelpad, ax.yaxis.labelpad = scene.spec.labelpad
    if distances:
        fig.canvas.draw()
    for scene in scenes:
        scene.fire("draw_layout", fig, scene.axes)
        scene.close("draw_layout")
    if not (distances or has_callbacks):
        return
    fig.canvas.draw()
    _fit_label_panels(scenes, fig)


def apply_limits(ax, limits):
    """Set the limits of each axis of ax whose AxisLimits differ from matplotlib's defaults, from the data drawn on ax
    so far (ax.dataLim)."""
    for name, interval, setter in (("x", ax.dataLim.intervalx, ax.set_xlim), ("y", ax.dataLim.intervaly, ax.set_ylim)):
        lim = limits.get(name)
        if lim is not None and not lim.is_default():
            setter(*lim.resolve(*interval))
        if lim is not None and lim.inverted:
            (ax.invert_xaxis if name == "x" else ax.invert_yaxis)()


def _tick_step(locations):
    return float(locations[1] - locations[0]) if len(locations) > 1 else None


def capture(fig, ax, size):
    """The axes geometry, as cnn_reader/gen_data._capture_close reads it after saving; size is the saved image's."""
    x0, y0, w, h = ax.get_position().bounds
    xt, yt = ax.get_xticks(), ax.get_yticks()
    return dict(xlim=ax.get_xlim(), ylim=ax.get_ylim(), pos=(x0, y0, w, h), size=[int(size[0]), int(size[1])],
                y_offset_text=ax.yaxis.get_offset_text().get_text(),
                x_step=_tick_step(xt), y_step=_tick_step(yt))


def axes_geometry(ax):
    """Limits, position (figure fractions), offset text and tick steps of any axes (None when it has under two
    ticks)."""
    xt, yt = ax.get_xticks(), ax.get_yticks()
    return dict(xlim=ax.get_xlim(), ylim=ax.get_ylim(), pos=ax.get_position().bounds,
                y_offset_text=ax.yaxis.get_offset_text().get_text(),
                x_step=_tick_step(xt), y_step=_tick_step(yt))


def fraction_to_pixels(frac, fig, dpi, size):
    """Figure fractions -> pixels of the saved image. Agg draws the figure at figsize·dpi pixels (a float) on a canvas
    truncated to whole pixels, with the figure's bottom at the canvas's bottom row: x = fx·W_f, y = H_img − fy·H_f."""
    W_f, H_f = fig.get_size_inches() * dpi
    frac = np.asarray(frac, float).reshape(-1, 2)
    return np.column_stack([frac[:, 0] * W_f, size[1] - frac[:, 1] * H_f])


def to_pixels(fig, ax, xy, dpi, size):
    """Data coordinates of `ax` -> pixels of the saved image (see the module docstring)."""
    disp = ax.transData.transform(np.asarray(xy, float).reshape(-1, 2))
    return fraction_to_pixels(fig.transFigure.inverted().transform(disp), fig, dpi, size)


def cover_boxes(scene, fig):
    """Boxes (display pixels) drawn over the plot: legends, tight boxes of axes without rows (except transparent
    twins), and registered texts including their frames. Call after the final layout."""
    from .texts import text_box
    renderer = fig.canvas.get_renderer()
    boxes = [a.get_legend().get_window_extent(renderer) for a in scene.axes.values()
             if a.get_legend() is not None and a.get_legend().get_visible()]
    main = scene.axes["main"]
    for name, ax in scene.axes.items():
        if scene.axes_meta[name]["rows"] or not ax.get_visible():
            continue
        same_box = np.allclose(ax.get_position().bounds, main.get_position().bounds, rtol=0, atol=1e-12)
        if same_box and (not ax.patch.get_visible() or ax.patch.get_facecolor()[3] == 0):
            continue  # a transparent twin's box is not a cover (its legend and registered texts still are)
        box = ax.get_tightbbox(renderer)
        if box is not None:
            boxes.append(box)
    for group in scene.texts._added.values():
        for artist in group:
            if artist.get_visible() and artist.get_text():
                box = artist.get_window_extent(renderer)
                if not np.array_equal(box.get_points(), Bbox.unit().get_points()):  # an annotation not drawn
                    boxes.append(text_box(artist, renderer))
    return boxes


def add_covers(scene, fig, dpi, size, points):
    """points with the corners of each cover box (cover_boxes) in pixels of the saved image, named ("cover_tl", k),
    ("cover_tr", k), ("cover_br", k), ("cover_bl", k): the image stage moves them with the other points, and a
    point's `covered` flag is judged on the final image (labels.covered_points)."""
    boxes = cover_boxes(scene, fig)
    if not boxes:
        return points
    to_frac = fig.transFigure.inverted().transform
    names, xy, of_axes = list(points["names"]), [points["xy"]], list(points["axes"])
    for k, b in enumerate(boxes):
        corners = [(b.x0, b.y1), (b.x1, b.y1), (b.x1, b.y0), (b.x0, b.y0)]  # tl, tr, br, bl on the screen
        xy.append(fraction_to_pixels(to_frac(np.array(corners, float)), fig, dpi, size))
        names += [(f"cover_{corner}", k) for corner in ("tl", "tr", "br", "bl")]
        of_axes += ["main"] * 4
    return {**points, "names": names, "xy": np.concatenate(xy).reshape(-1, 2), "axes": of_axes}


def event_points(scene, fig, dpi, size):
    """Axes corners and each event's recorded points in the original pixels. Carry both physical tangent
    intersections through every image transform before identifying their left and right sides."""
    from .appearances import collect
    names, xy, of_axes = [], [], []

    def add_box(axes_name, ax):
        x0, y0, w, h = ax.get_position().bounds
        corners = [("box_tl", (x0, y0 + h)), ("box_tr", (x0 + w, y0 + h)), ("box_br", (x0 + w, y0)),
                   ("box_bl", (x0, y0))]
        xy.extend(fraction_to_pixels([f for _, f in corners], fig, dpi, size))
        names.extend((name,) if axes_name == "main" else (name, axes_name) for name, _ in corners)
        of_axes.extend([axes_name] * 4)

    for name, ax in scene.axes.items():
        if name == "main" or scene.axes_meta[name]["rows"]:
            add_box(name, ax)

    def add_curve(c, *, original):
        for line in c.lines:
            ax = scene.axes[line.axes_name]
            for j, ev in enumerate(line.drawn_events):
                if original:
                    ev.plot_points = boundaries.plot_points(scene.units, line, ev, recording=True)
                for kind, point in ev.plot_points.items():
                    names.append((kind, c.index, j) if not line.branch else (kind, c.index, j, line.branch))
                    xy.append(to_pixels(fig, ax, point, dpi, size)[0])
                    of_axes.append(line.axes_name)

    drawn = {line.curve for line in scene.spec.lines if line.curve is not None}
    for c in scene.curves:
        if c.index in drawn:
            add_curve(c, original=True)
    scene.appearances = collect(scene)
    used = set(of_axes)
    for c in scene.appearances:
        if c.axes_name not in used:
            add_box(c.axes_name, scene.axes[c.axes_name])
            used.add(c.axes_name)
        add_curve(c, original=False)
    return {"names": names, "xy": np.array(xy, float).reshape(-1, 2), "axes": of_axes}


def event_plot_points(scene, c, ev):
    """Plot-unit anchors for layout and annotations, including those outside the recording."""
    return boundaries.plot_points(scene.units, c, ev, recording=False)
