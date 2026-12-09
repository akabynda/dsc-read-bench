"""The drawing spec and the renderer. With every mutator off the renderer makes the same matplotlib calls as render.draw,
in the same order, and saves at 150 dpi; with several curves it draws as cnn_reader/gen_multi.draw.

After saving it records, in pixels of the saved image, the corners of the axes box and the points of every drawn event.
Pixel coordinates are continuous, origin at the top-left corner of the image, x to the right, y down: the pixel in
column c and row r covers [c, c + 1) × [r, r + 1).
"""
import io
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_hex
from PIL import Image


@dataclass
class Label:
    """An axis label in parts: name, unit and the exo note, put together by text()."""
    name: str | None
    unit: str | None = None
    exo: str | None = None
    template: str = "{name} ({unit})"     # name with unit
    exo_template: str = "{text}, {exo}"   # what goes before the exo note
    override: str | None = None           # the whole text, if set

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


@dataclass
class Title:
    """The default title, from fields: sample masses and heating rates of the curves, in curve order, and their
    directions of recording. One curve gives the base title, "Sample mass 5.2 mg, heating rate 10 K/min"; several
    give all masses ("Sample mass 5.2, 7.1 mg, ..."), one rate if all are equal or all rates in order, and "heating",
    "cooling" or "heating/cooling"."""
    masses: list               # mg, per curve
    rates: list                # K/min, per curve
    directions: list           # "heating" or "cooling", per curve
    template: str = "Sample mass {masses} mg, {direction} rate {rates} K/min"
    wrap: bool = False         # break into lines that fit the figure's width; set when the plot has several curves
    override: str | None = None  # the whole text, if set

    def fields(self):
        rates = self.rates if len(set(self.rates)) > 1 else self.rates[:1]
        kinds = [d for d in ("heating", "cooling") if d in self.directions]
        return {"masses": ", ".join(f"{m}" for m in self.masses), "rates": ", ".join(f"{r:g}" for r in rates),
                "direction": "/".join(kinds)}

    def text(self):
        return self.override if self.override is not None else self.template.format(**self.fields())


WRAP_WIDTH = 0.85  # share of the figure's width a wrapped title may take: it is centered on the axes, not the figure


def wrap_title(title, width_of, max_width):
    """Break a title after commas into lines no wider than max_width; width_of(text) measures a candidate line."""
    lines, line = [], None
    for part in title.split(", "):
        candidate = part if line is None else f"{line}, {part}"
        if line is not None and width_of(candidate) > max_width:
            lines.append(line + ",")
            candidate = part
        line = candidate
    return "\n".join(lines + [line])


@dataclass
class LineSpec:
    curve: int | None     # index of the curve it draws; None for a line that is not a curve (decoration)
    x: np.ndarray
    y: np.ndarray
    kw: dict              # keyword arguments of ax.plot
    axes: str = "main"    # name of the axes it is drawn on (scene.axes)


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


def render(scene):
    """Draw scene.spec, save it as PNG bytes, record the axes geometry and the event points. Returns the bytes.
    A curve's color, line handle and axes are those of its first LineSpec, set right after the lines are plotted.
    The figure is closed whatever happens."""
    spec = scene.spec
    with plt.rc_context(spec.rc):
        fig, ax = plt.subplots(figsize=spec.figsize)
        try:
            return _draw(scene, spec, fig, ax)
        finally:
            plt.close(fig)
            scene.axes = {}


def _draw(scene, spec, fig, ax):
    scene.axes = {"main": ax}
    scene.fire("draw_axes", fig, scene.axes)
    scene.close("draw_axes")
    handles = [scene.axes[line.axes].plot(line.x, line.y, **line.kw)[0] for line in spec.lines]
    scene.line_handles = handles
    seen = set()
    for line, handle in zip(spec.lines, handles):
        if line.curve is not None and line.curve not in seen:
            seen.add(line.curve)
            c = scene.curves[line.curve]
            c.color, c.handle, c.axes_name = to_hex(handle.get_color()), handle, line.axes
    if spec.grid is not None:
        ax.grid(**spec.grid)
    if spec.minorticks:
        ax.minorticks_on()
    if spec.tick_params is not None:
        ax.tick_params(**spec.tick_params)
    if spec.facecolor is not None:
        ax.set_facecolor(spec.facecolor)
    if spec.legend is not None:
        ax.legend(**spec.legend)
    scene.fire("draw_curves", fig, scene.axes)
    scene.close("draw_curves")
    ax.set_xlabel(spec.xlabel.text())
    ax.set_ylabel(spec.ylabel.text())
    if spec.title is not None:
        title = ax.set_title(spec.title.text(), **spec.title_kw)
        if spec.title.wrap:
            renderer = fig.canvas.get_renderer()

            def width_of(text):
                title.set_text(text)
                return title.get_window_extent(renderer).width

            title.set_text(wrap_title(spec.title.text(), width_of, WRAP_WIDTH * fig.bbox.width))
        scene.title_text = title.get_text()
    scene.fire("draw_labels", fig, scene.axes)
    scene.close("draw_labels")
    scene.texts.apply_styles()
    fig.tight_layout()
    scene.fire("draw_final", fig, scene.axes)
    scene.close("draw_final")
    scene.texts.apply_styles()
    buf = io.BytesIO()
    fig.savefig(buf, dpi=spec.dpi, format="png")
    png = buf.getvalue()
    size = Image.open(io.BytesIO(png)).size
    scene.geometry = capture(fig, ax, size)
    scene.points = event_points(scene, fig, spec.dpi, size)
    return png


def capture(fig, ax, size):
    """The axes geometry, as cnn_reader/gen_data._capture_close reads it after saving; size is the saved image's."""
    x0, y0, w, h = ax.get_position().bounds
    xt, yt = ax.get_xticks(), ax.get_yticks()
    return dict(xlim=ax.get_xlim(), ylim=ax.get_ylim(), pos=(x0, y0, w, h), size=[int(size[0]), int(size[1])],
                y_offset_text=ax.yaxis.get_offset_text().get_text(),
                x_step=float(xt[1] - xt[0]), y_step=float(yt[1] - yt[0]))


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


def event_points(scene, fig, dpi, size):
    """Named points in pixels: the four corners of the main axes box, and for every drawn event its peak top and onset
    (peaks) or its Tg point (steps), on the axes of the curve's first line. Every y comes through the curve's y_map:
    peak top and Tg on the noise-free curve, the onset on the curve without this event (its extended baseline), where
    the tangent of the construction meets it. The plot-unit points are kept in event.plot_points."""
    names = []
    x0, y0, w, h = scene.axes["main"].get_position().bounds
    corners = [("box_tl", (x0, y0 + h)), ("box_tr", (x0 + w, y0 + h)), ("box_br", (x0 + w, y0)), ("box_bl", (x0, y0))]
    xy = list(fraction_to_pixels([f for _, f in corners], fig, dpi, size))
    names += [(name,) for name, _ in corners]
    drawn = {line.curve for line in scene.spec.lines if line.curve is not None}
    for c in scene.curves:
        if c.index not in drawn:
            continue
        ax = scene.axes[c.axes_name]
        for j, ev in enumerate(c.drawn_events):
            ev.plot_points = event_plot_points(scene, c, ev)
            for kind, point in ev.plot_points.items():
                names.append((kind, c.index, j))
                xy.append(to_pixels(fig, ax, point, dpi, size)[0])
    return {"names": names, "xy": np.array(xy, float).reshape(-1, 2)}


def event_plot_points(scene, c, ev):
    """The points of a drawn event in plot units, through the curve's y_map: "peak" and "onset" of a peak, "tg" of a
    step. Usable from the layout stage on; the renderer keeps them in event.plot_points."""
    t, u, points = ev.truth, scene.units, {}
    on_curve = c.y_map(c.clean)
    if t.get("peak_C") is not None:
        points["peak"] = (u.x(t["peak_C"]), float(np.interp(t["peak_C"], c.T, on_curve)))
    if t.get("onset_C") is not None:
        without = c.y_map(c.clean - ev.profile(c.T))
        points["onset"] = (u.x(t["onset_C"]), float(np.interp(t["onset_C"], c.T, without)))
    if t.get("tg_C") is not None:
        points["tg"] = (u.x(t["tg_C"]), float(np.interp(t["tg_C"], c.T, on_curve)))
    return points
