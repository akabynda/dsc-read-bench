"""Item 55, axis-line-place: the line of an axis of the main axes, with its ticks and numbers, leaves the edge of the
plot, and the frame keeps all its sides («Стороны рамки на месте»). "outside": the bottom spine (horizontal axis), the
left spine (vertical) or both move outward by D, drawn from [A, B], 0 < A ≤ B < 1/2, in shares of the plot's side
along which they move (matplotlib's ("axes", -D) position: the axes box's height for the horizontal line, its width for
the vertical one). "through zero": the bottom spine is drawn at the vertical numbers' zero, when zero lies inside the
vertical limits, else it stays on the edge. The moved spine carries the ticks, numbers and label as matplotlib draws
them; the side of the frame it leaves is drawn again on the box edge by a FrameSide, which looks, when the figure is
drawn, as the moved spine does then (so items that color, thicken or hide the spines at draw_final reach it too). Done
at draw_labels, when the limits are set, before tight_layout, which makes room for the moved numbers; the axes box, its
corners and every point keep their meaning."""
from matplotlib.lines import Line2D

from ..mutator import Mutator
from ..params import Choice, FloatRange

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
        scene.on("draw_labels", lambda scene, fig, axes: m.record("at_zero", through_zero(axes["main"])))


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
