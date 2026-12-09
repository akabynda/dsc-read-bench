"""Item 134, region-mark: the region around one random event of the plot is outlined by a rectangle or an oval. The
figure is centred on the event (the top of a peak or the Tg of a step, from the right answers) and on the middle of
the drawn curve's span over the region; its width is p1 event widths (a peak's full width at half maximum, a step's
height over its steepest slope, both of the noise-free event) and its height p2 times the drawn curve's height over
that width.

The outline is an artist added at draw_curves under the curves; its corners join the data limits of its axes before
the core resolves the limits, so the axes take it in whole, as on the real panel with a box (cocrystal-27-fig5), and
the label rows follow the limits drawn. The curves and the right answers stay as they were."""
import numpy as np
from matplotlib.patches import Ellipse, Rectangle

from ..mutator import Mutator
from ..params import Choice, FloatRange

SHAPES = ("rectangle", "oval")
LINES = {"solid": "-", "dashed": "--"}
STYLE = {"edgecolor": "black", "lw": 1.0, "fill": False, "zorder": 1.9}  # under the curves (2), over the grid (1.5)


def event_width(T, dev, is_step):
    """The width of an event from its noise-free profile dev on the ascending grid T: a peak's full width at half
    maximum, its half-height crossings interpolated (the grid's end where it does not fall to half); a step's height
    over its steepest slope (generator.step_shape's width)."""
    size = np.abs(dev)
    if is_step:
        span = np.ptp(dev)
        return float(span / np.max(np.abs(np.gradient(dev, T))))
    i = int(np.argmax(size))
    half = size[i] / 2
    below = np.flatnonzero(size[:i] < half)
    left = T[0] if not below.size else np.interp(half, size[below[-1]:below[-1] + 2], T[below[-1]:below[-1] + 2])
    above = np.flatnonzero(size[i:] < half)
    if not above.size:
        right = T[-1]
    else:
        k = i + above[0]
        right = np.interp(half, size[k - 1:k + 1][::-1], T[k - 1:k + 1][::-1])
    return float(right - left)


def center(ev):
    """Where an event is: its top or its Tg, from the right answers."""
    return ev.truth["peak_C"] if ev.truth["peak_C"] is not None else ev.truth["tg_C"]


def region(scene, line, ev, p1, p2):
    """(x centre, y centre, width, height) of the figure, plot units."""
    x0 = scene.units.x(center(ev))
    width = p1 * event_width(line.fine, ev.profile(line.fine), ev.is_step)
    a, b = x0 - width / 2, x0 + width / 2
    inside = (line.x > a) & (line.x < b)
    ys = np.concatenate([np.interp([a, b], line.x, line.y), line.y[inside]])
    low, high = float(np.nanmin(ys)), float(np.nanmax(ys))
    return float(x0), (low + high) / 2, float(width), p2 * (high - low)


def apply(scene, m):
    shape, style, p1, p2 = m.draw("shape"), LINES[m.draw("line")], m.draw("width"), m.draw("height")
    events = [(line, ev) for c in scene.curves for line in c.lines for ev in line.drawn_events]
    chosen = events[int(m.rng.integers(len(events)))] if events else None
    if chosen is not None:
        m.record("event", [chosen[0].index, chosen[0].branch, chosen[1].index])

    def draw(scene, fig, axes):
        if chosen is None or chosen[0].handle is None:  # no event, or a line not drawn
            return
        line, ev = chosen
        x, y, w, h = region(scene, line, ev, p1, p2)
        if shape == "rectangle":
            artist = Rectangle((x - w / 2, y - h / 2), w, h, ls=style, **STYLE)
        else:
            artist = Ellipse((x, y), w, h, ls=style, **STYLE)
        artist.set_in_layout(False)
        ax = axes[line.axes_name]
        ax.add_artist(artist)
        ax.update_datalim([(x - w / 2, y - h / 2), (x + w / 2, y + h / 2)])  # its box, the oval's too
        ax.autoscale_view()  # also when the limits were read before: they take the box in, unless set by hand
        m.record("region", [x, y, w, h])

    scene.on("draw_curves", draw)


MUTATOR = Mutator(
    number=134, key="region-mark", stage="draw", title="Outlined region", apply=apply,
    params={"shape": Choice(SHAPES), "line": Choice(tuple(LINES)), "width": FloatRange(lo=1),
            "height": FloatRange(lo=1)},
)
