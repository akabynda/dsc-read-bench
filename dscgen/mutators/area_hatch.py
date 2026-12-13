"""Item 97, area-hatch: the area between a peak and the straight line under it is hatched or filled. The line joins two
points of the drawn curve, one left and one right of the top, at t1 and t2 peak widths from it (the full width at half
maximum of the noise-free peak), but not beyond the ends of the recording or half the way to a neighbouring event of
the curve. An identical chord already drawn by item 92 keeps its line style. The area follows the drawn curve
between the two points.

Decoration only: the area and the line are artists added at draw_final under the curves, clipped to the axes, so the
axis limits, the curves, the right answers and the label rows stay as they were."""
from ..constructions import chosen_peaks, fwhm, center, bounds, ends
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

from ..draw import add_decoration
from ..mutator import Mutator
from ..params import Choice, FloatRange

WHICH = ("all", "one per curve")
LOOKS = ("hatch", "fill")
LINE = {"color": "black", "lw": 0.8, "zorder": 1.9}  # under the curves (2), over the grid (1.5)
HATCH = {"hatch": "///", "hatchcolor": "0.4", "facecolor": "none", "edgecolor": "none", "lw": 0, "zorder": 1.8}
FILL_ALPHA = 0.3  # the fill is the curve's color, this opaque


def area(scene, line, T1, T2):
    """The outline of the area, plot units: the drawn curve from T1 to T2 (its points between them and the two ends on
    its polyline), closed by the straight line back from T2 to T1."""
    x1, x2 = scene.units.x(T1), scene.units.x(T2)
    inside = (line.x > x1) & (line.x < x2)
    x = np.concatenate([[x1], line.x[inside], [x2]])
    y = np.concatenate([np.interp([x1], line.x, line.y), line.y[inside], np.interp([x2], line.x, line.y)])
    return np.column_stack([x, y])


def apply(scene, m):
    which, look, t1, t2 = m.draw("events"), m.draw("look"), m.draw("offset"), m.draw("offset")
    chosen = chosen_peaks(scene, m, which)

    def draw(scene, fig, axes):
        for line, ev in chosen:
            if line.handle is None:  # a line not drawn
                continue
            ax = axes[line.axes_name]
            T1, T2 = ends(line, ev, t1, t2)
            xy = area(scene, line, T1, T2)
            if look == "hatch":
                patch = Polygon(xy, closed=True, **HATCH)
            else:
                patch = Polygon(xy, closed=True, facecolor=line.color, alpha=FILL_ALPHA, edgecolor="none", lw=0,
                                zorder=1.8)
            add_decoration(ax, patch)
            temperatures = [float(T1), float(T2)]
            # Each branch owns its events. Compare both clipped ends on this event only.
            if temperatures not in ev.info.get("peak-line", {}).get("ends_C", ()):
                add_decoration(ax, Line2D(xy[[0, -1], 0], xy[[0, -1], 1], **LINE))
            m.record("ends_C", temperatures, into=ev)

    scene.on("draw_final", draw)


MUTATOR = Mutator(
    number=97, _stream_id=131, key="area-hatch", stage="draw", title="Hatched area of a peak", apply=apply,
    params={"events": Choice(WHICH), "look": Choice(LOOKS), "offset": FloatRange(lo=1)},
)
