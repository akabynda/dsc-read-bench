"""Item 96, horizontal-line: a horizontal line runs through the whole width of the axes, at zero or at the level where
a random curve starts: its noise-free value at the start of recording (the left end on heating, the right end on
cooling), the baseline the recording starts on. Zero is drawn only when it lies within the vertical limits.

Decoration only: the line is an artist added at draw_final, once the axis limits are final, under the curves and
clipped to the axes, so the axis limits, the curves, the right answers and the label rows stay as they were."""
from matplotlib.lines import Line2D

from ..draw import add_decoration
from ..mutator import Mutator
from ..params import Choice

LEVELS = ("zero", "curve start")
LINES = {"solid": "-", "dashed": "--", "dotted": ":"}
STYLE = {"color": "black", "lw": 0.8, "zorder": 1.9}  # under the curves (2), over the grid (1.5)


def start_level(c):
    """The noise-free curve at the start of its recording, plot units."""
    i = 0 if c.direction == "heating" else len(c.T) - 1
    return float(c.y_map(c.clean)[i])


def apply(scene, m):
    level, style = m.draw("level"), LINES[m.draw("line")]
    curve = None
    if level == "curve start":
        curve = scene.curves[int(m.rng.integers(len(scene.curves)))]
        m.record("curve", curve.index)

    def draw(scene, fig, axes):
        if curve is None:
            ax, y = axes["main"], 0.0
            low, high = sorted(ax.get_ylim())
            if not low <= y <= high:
                m.record("drawn", False)
                return
        else:
            if curve.handle is None:  # a curve not drawn
                m.record("drawn", False)
                return
            ax, y = axes[curve.axes_name], start_level(curve)
        artist = Line2D([0, 1], [y, y], transform=ax.get_yaxis_transform(), ls=style, **STYLE)
        add_decoration(ax, artist)  # not ax.plot or axhline: the data limits stay those of the curves
        m.record("drawn", True)
        m.record("y", y)

    scene.on("draw_final", draw)


MUTATOR = Mutator(
    number=96, _stream_id=130, key="horizontal-line", stage="draw", title="Horizontal line", apply=apply,
    params={"level": Choice(LEVELS), "line": Choice(tuple(LINES))},
)
