"""Item 63, title-distance: the distance from the numbers of an axis to its label, 4 points in the base, is drawn for
each axis from [A, B] points. A negative distance lets the label overlap the numbers. The label is placed after the
core has laid the axes out as in the base; when it then lies beyond the pad kept at the figure's edge, the figure grows
there, with the axes keeping their size, so that the label fits."""
from ..mutator import Mutator
from ..params import FloatRange

PAD_PT = 1.08 * 10  # tight_layout's pad (1.08) times the font size, the space kept between a label and the edge
TOLERANCE_PX = 0.5  # a label this close to the pad is where the layout put it


def shift_axes(fig, old_size, dx_px, dy_px):
    """Grow the figure by dx_px to the left and dy_px at the bottom, every axes keeping its size and its distance from
    the right and top edges."""
    w, h = old_size
    new_w, new_h = w + dx_px, h + dy_px
    positions = [(ax, ax.get_position().bounds) for ax in fig.axes]
    dpi = fig.dpi
    fig.set_size_inches(new_w / dpi, new_h / dpi)
    for ax, (x, y, bw, bh) in positions:
        ax.set_position(((x * w + dx_px) / new_w, (y * h + dy_px) / new_h, bw * w / new_w, bh * h / new_h))


def apply(scene, m):
    dx, dy = m.draw("distance"), m.draw("distance")

    def place(scene, fig, axes):
        ax = axes["main"]
        ax.xaxis.labelpad, ax.yaxis.labelpad = dx, dy
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        pad = PAD_PT * fig.dpi / 72
        grow_x = grow_y = 0.0
        if ax.yaxis.label.get_text():
            grow_x = max(0.0, pad - ax.yaxis.label.get_window_extent(renderer).x0 - TOLERANCE_PX)
        if ax.xaxis.label.get_text():
            grow_y = max(0.0, pad - ax.xaxis.label.get_window_extent(renderer).y0 - TOLERANCE_PX)
        if grow_x or grow_y:
            shift_axes(fig, (fig.bbox.width, fig.bbox.height), grow_x, grow_y)
    scene.on("draw_final", place)


MUTATOR = Mutator(
    number=63, key="title-distance", stage="draw", title="Distance from the numbers to the label", apply=apply,
    params={"distance": FloatRange()},
)
