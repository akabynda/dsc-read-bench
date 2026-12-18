"""Item 77, zoom-panel: beside the plot, on the right or below, stands a second plot with its own axes: the same lines
on a stretch around one random event, r of its widths long and not past the ends of its curve's recording. The figure
grows by the second plot's size (spec.make_figure), so the plot keeps its own. The second axes contributes repeated
events to the visual table only. A figure of panels draws each panel on its cell, and another
item may already make the figure itself (spec.make_figure): on such a plot nothing is done, and the record says why."""
from ..zooms import drawn_events, stretch, copy_lines
import matplotlib.pyplot as plt

from ..draw import fit_y_label
from ..mutator import Mutator
from ..numbers import install
from ..params import Choice, FloatRange

AXES = "zoom"
SIDES = ("right", "bottom")
MARGIN = 0.05  # of the stretch's data range above and below it, as matplotlib's margins


def apply(scene, m):
    spec = scene.spec
    if scene.panel or len(scene.panels) > 1 or tuple(scene.grid) != (1, 1):
        m.record("not_applied", "a panel of a figure")
        return
    if spec.make_figure is not None:
        m.record("not_applied", "the figure is made by another item")
        return
    events = drawn_events(scene)
    if not events:
        m.record("event", None)
        return
    k = int(m.rng.integers(len(events)))
    line, ev = events[k]
    m.record("event", [line.index, line.branch, ev.index])
    r, side = m.draw("length"), m.draw("side")
    lo, hi = stretch(line, ev, r)
    m.record("stretch_C", [lo, hi])

    def make(spec):
        w, h = spec.figsize
        if side == "right":
            fig, (main, zoom) = plt.subplots(1, 2, figsize=(2 * w, h))
        else:
            fig, (main, zoom) = plt.subplots(2, 1, figsize=(w, 2 * h))
        return fig, {"main": main, AXES: zoom}

    spec.make_figure = make
    spec.axes_meta[AXES] = {"panel": 0, "rows": False}

    def draw(scene, fig, axes):
        if AXES not in axes:  # an item after this one made the figure itself
            m.record("not_applied", "the figure is made by another item")
            return
        main, source, zoom = axes["main"], axes[line.axes_name], axes[AXES]  # source: the axes of the event's line
        x0, x1 = sorted((scene.units.x(lo), scene.units.x(hi)))
        ys = copy_lines(source, zoom, x0, x1, scene=scene, name=AXES)
        zoom.set_xlim(*((x1, x0) if main.xaxis_inverted() else (x0, x1)))
        if ys.size:
            y0, y1 = float(ys.min()), float(ys.max())
            pad = MARGIN * (y1 - y0) if y1 > y0 else max(abs(y0), 1.0) * MARGIN
            zoom.set_ylim(*((y1 + pad, y0 - pad) if source.yaxis_inverted() else (y0 - pad, y1 + pad)))
        if spec.grid is not None:
            zoom.grid(**spec.grid)
        if spec.minorticks:
            zoom.minorticks_on()
        if spec.tick_params is not None:
            zoom.tick_params(**spec.tick_params)
        if spec.facecolor is not None:
            zoom.set_facecolor(spec.facecolor)
        install(zoom, spec.ticks, spec.numbers)
        zoom.set_xlabel(main.get_xlabel(), rotation=main.xaxis.label.get_rotation())
        label = zoom.set_ylabel(main.get_ylabel(), rotation=main.yaxis.label.get_rotation())
        if label.get_rotation() == 0:
            label.set_multialignment("center")
        fit_y_label(label)
        if main.get_title():
            zoom.set_title(main.get_title(), **spec.title_kw)

    scene.on("draw_labels", draw)


MUTATOR = Mutator(
    number=77, _stream_id=109, key="zoom-panel", stage="draw", title="Zoomed plot beside", apply=apply,
    params={"side": Choice(SIDES), "length": FloatRange(lo=1, lo_open=True)},
)
