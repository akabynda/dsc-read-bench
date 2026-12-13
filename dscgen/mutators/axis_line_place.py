"""Item 55, axis-line-place: the line of an axis of the main axes, with its ticks and numbers, leaves the edge of the
plot, and the frame keeps all its sides («Стороны рамки на месте»). "outside": the bottom spine (horizontal axis), the
left spine (vertical) or both move outward by D, drawn from [A, B], 0 < A ≤ B < 1/2, in shares of the plot's side
along which they move (matplotlib's ("axes", -D) position: the axes box's height for the horizontal line, its width for
the vertical one). "through zero": the bottom spine is drawn at the vertical numbers' zero, when zero lies inside the
vertical limits, else it stays on the edge. The moved spine carries the ticks, numbers and label as matplotlib draws
them; the side of the frame it leaves is drawn again on the box edge by a FrameSide, which looks, when the figure is
drawn, as the moved spine does then (so items that color, thicken or hide the spines at draw_final reach it too). Done
at draw_labels, when the limits are set, before tight_layout, which makes room for the moved numbers; the axes box, its
corners and every point keep their meaning. At an interior zero the row of numbers and its title are fitted
against the printed strokes at the output resolution."""
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation

from ..mutator import Mutator
from ..params import Choice, FloatRange
from ..scene import PlotFailed

SPINES = {"horizontal": ("bottom",), "vertical": ("left",), "both": ("bottom", "left")}
EDGES = {"bottom": ((0, 1), (0, 0)), "left": ((0, 0), (0, 1))}  # the box edge of each side, axes fractions


class FrameSide(Line2D):
    """A side of the frame on the box edge, in axes fractions, drawn as the spine of that side looks when the figure is
    drawn: its visibility, color, width and line style, over the curves as spines are."""

    def __init__(self, ax, side):
        super().__init__(*EDGES[side], transform=ax.transAxes, clip_on=False, solid_capstyle="projecting",
                         zorder=ax.spines[side].get_zorder())
        self.spine = ax.spines[side]

    def draw(self, renderer):
        spine = self.spine
        if not spine.get_visible():
            return
        self.set_color(spine.get_edgecolor())
        self.set_linewidth(spine.get_linewidth())
        self.set_linestyle(spine.get_linestyle())
        super().draw(renderer)


def keep_frame(ax, sides):
    for side in sides:
        ax.add_artist(FrameSide(ax, side))


def move_outward(ax, spines, distance):
    keep_frame(ax, spines)
    for name in spines:
        ax.spines[name].set_position(("axes", -distance))


def through_zero(ax):
    """The bottom spine at y = 0 when zero is inside the vertical limits; returns whether it moved."""
    low, high = sorted(ax.get_ylim())
    if low < 0 < high:
        keep_frame(ax, ("bottom",))
        ax.spines["bottom"].set_position(("data", 0))
        return True
    return False


def _obstacles(axes, labels, renderer):
    """Stroke mask at output dpi, indexed from the bottom. Exclude grid lines and the labels being positioned."""
    renderer.clear()
    for ax in axes.values():
        if not ax.get_visible():
            continue
        artists = [*ax.lines, *ax.texts, *ax.patches, *ax.collections, ax.title]
        if ax.get_legend() is not None:
            artists.append(ax.get_legend())
        if ax.axison:
            artists.extend(ax.spines.values())
            for axis in (ax.xaxis, ax.yaxis):
                if axis.get_visible():
                    artists.extend((axis.label, axis.offsetText))
                    for tick in axis._update_ticks():
                        artists.extend((tick.tick1line, tick.tick2line, tick.label1, tick.label2))
        for artist in artists:
            if artist.get_visible() and artist not in labels:
                artist.draw(renderer)
    return np.asarray(renderer.buffer_rgba())[::-1, :, 3]


def _free_x(mask, frame, y, box, movable):
    """Closest horizontal translation fitting the title on these rows, or None."""
    bottom, top = int(np.floor(y)), int(np.ceil(y + box.height))
    if bottom < frame.y0 or top > frame.y1:
        return None
    left, right = int(np.ceil(frame.x0)), int(np.floor(frame.x1))
    busy = mask[bottom:top, left:right].any(axis=0)
    gaps = np.flatnonzero(np.diff(np.r_[False, ~busy, False])).reshape(-1, 2) + left
    # Include the partially covered pixel on either side of the advance box (e.g. the T in Temperature).
    shifts = [float(np.clip(0, a + 1 - box.x0, b - 1 - box.x1)) for a, b in gaps if b - a >= box.width + 2]
    return min((v for v in shifts if movable or v == 0), key=abs, default=None)


def _fit_inside(scene, ax, mask, renderer, ticks, title):
    """Keep numbers on one side of zero and close to their ticks. Measure the pad from the outermost number."""
    frame = ax.bbox
    boxes = []
    for tick in ticks:
        box = tick.get_window_extent(renderer)
        if box.x0 < frame.x0 or box.x1 > frame.x1:
            tick.set_ha("left" if box.x0 < frame.x0 else "right")
            box = tick.get_window_extent(renderer)
        boxes.append(box)
    zero = ax.transData.transform((0, 0))[1]
    low, high = min((b.y0 for b in boxes), default=zero), max((b.y1 for b in boxes), default=zero)
    if any(b.x0 < frame.x0 or b.x1 > frame.x1 for b in boxes):
        return None
    columns = [mask[:, int(np.floor(b.x0)):int(np.ceil(b.x1))].any(axis=1) for b in boxes]
    if columns:
        occupied = np.cumsum(np.vstack([np.zeros(len(boxes), int), np.column_stack(columns)]), axis=0)
    along = scene.runs.get("title-along")
    # End-aligned captions must also move inward to clear the vertical frame stroke.
    movable = not (along and along.applied and title is not None and title.get_ha() == "center")
    gap = ax.xaxis.labelpad * renderer.dpi / 72
    caption = title.get_window_extent(renderer) if title is not None else None
    # Reflect the row about zero first, then move out in single output pixels up to the frame's edges.
    shifts = {above: np.full(len(boxes), np.nan) for above in (False, True)}
    for distance in range(int(np.ceil(frame.height))):
        for above, dy in ((False, -distance), (True, 2 * zero - high - low + distance)):
            a, b = int(np.floor(low + dy)), int(np.ceil(high + dy))
            if a < frame.y0 or b > frame.y1:
                continue
            free = occupied[b] == occupied[a] if boxes else np.array([], bool)
            row = shifts[above]
            row[free & np.isnan(row)] = dy
            if np.isnan(row).any() or (boxes and not free.any()):
                continue
            # Move only one number if the title needs more clearance.
            if caption is None:
                return row, 0, 0
            y = high + dy + gap if above else low + dy - gap - caption.height
            dx = _free_x(mask, frame, y, caption, movable)
            if dx is not None:
                if boxes and not np.any(row == dy):
                    row[np.flatnonzero(free)[0]] = dy
                return row, dx, y - caption.y0


def fit_inside(scene, fig, axes):
    """Use the final linewidths, fonts and pixel grid. Keep the zero spine and every tick at its data position."""
    ax = axes["main"]
    old = fig.dpi
    try:
        fig.set_dpi(scene.panels[0].spec.dpi)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        ticks = [t.label1 for t in ax.xaxis._update_ticks() if t.label1.get_visible() and t.label1.get_text()]
        title = ax.xaxis.label
        if not title.get_visible() or not title.get_text():
            title = None
        if not ticks and title is None:
            return
        mask = _obstacles(axes, {*ticks, title}, renderer)
        fit = _fit_inside(scene, ax, mask, renderer, ticks, title)
        if fit is None:
            raise PlotFailed("axis-line-place: no clear row for the temperature numbers and title at zero")
        shifts, dx, title_dy = fit
        for label, dy in zip(ticks, shifts):
            label.set_transform(label.get_transform() + ScaledTranslation(0, dy / fig.dpi, fig.dpi_scale_trans))
        if title is not None:
            anchor = title.get_transform().transform(title.get_position())
            ax.xaxis.set_label_coords(*ax.transAxes.inverted().transform(anchor + (dx, title_dy)))
    finally:
        fig.set_dpi(old)


def apply(scene, m):
    if m.draw("place") == "outside":
        spines, distance = SPINES[m.draw("which")], m.draw("distance")

        def move(scene, fig, axes):
            main = axes["main"]
            move_outward(main, spines, distance)
            if "left" in spines:
                for name, ax in axes.items():
                    if (ax in main.child_axes and scene.axes_meta[name]["rows"]
                            and ax.get_shared_x_axes().joined(main, ax)):
                        move_outward(ax, ("left",), distance)
        scene.on("draw_labels", move)
    else:
        def move(scene, fig, axes):
            strips = scene.runs.get("strips")
            if strips and "bands" in strips.values:
                zeros = [name for name, ax in axes.items() if name.startswith("strip ")
                         and min(ax.get_ylim()) < 0 < max(ax.get_ylim())]
                m.record("strip_zeros", zeros)
                m.record("at_zero", False)
                m.record("reason", "strips share one temperature axis at the bottom")
                return
            moved = through_zero(axes["main"])
            m.record("at_zero", moved)
            if moved:
                scene.on("draw_final", fit_inside)
            else:
                m.record("reason", "zero is not inside the vertical limits")
        scene.on("draw_labels", move)


def warn(settings, cfg):
    """Item 32's offset of at least A times the curves' range keeps zero off most plots: there the line stays."""
    offset = cfg.mutators.get("y-offset")
    if "through zero" in settings["place"] and offset and offset["on"]:
        a, b = offset["offset"]
        return [f"through zero with y-offset on: its offset of {a:g} to {b:g} times the curves' range moves zero off "
                f"the plot unless it shifts curves lying on one side of zero towards it; where zero is off the plot "
                f"the horizontal axis stays on the edge"]
    return []


MUTATOR = Mutator(
    number=55, _stream_id=80, key="axis-line-place", stage="draw", title="Place of the axis line",
    apply=apply, warn=warn,
    params={"place": Choice(("outside", "through zero")),
            "which": Choice(("horizontal", "vertical", "both")),
            "distance": FloatRange(lo=0, hi=0.5, lo_open=True, hi_open=True)},
)
