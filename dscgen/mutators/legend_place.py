"""Item 103, legend-place: with a legend (a lone curve's too, named first in one of the core's formats, as item 98 names
it, unless another item has), the legend stands inside the frame at a random place (its lower left corner at shares
u, v of the room the frame leaves, set again after tight_layout so it stays whole inside), right of the frame (the
title then wrapped again to fit beside it), or under the x axis and its label in as many columns as fit the figure,
counted at the names' font size, the heading's width included. The corner it took in the core's rule is given back;
inside, the corner nearest to it is marked taken for other corner texts. A legend or title right of the frame that
still leaves the figure fails the plot (PlotFailed)."""
import math

from matplotlib import rcParams
from matplotlib.font_manager import FontProperties
from matplotlib.text import Text
from matplotlib.transforms import ScaledTranslation

from .. import streams
from ..draw import WRAP_WIDTH, wrap_title
from ..mutator import Mutator
from ..params import Choice
from ..scene import PlotFailed
from ..stages import NAME_FORMATS, curve_names

PLACES = ("inside", "outside right", "below")
PAD = 0.01          # inside: share of the frame kept free between the legend and the frame
GAP_PT = 2.0        # below: between the x axis label and the legend's box
MAX_COLUMNS = 6
SPACING_EM = 2.0 + 0.8 + 2.0  # matplotlib's handle length, handle-text pad and column spacing, in font sizes
TOLERANCE_PX = 0.5


def name_unnamed(scene):
    """Curves without a name (a lone curve: the core names only several) get one in a format of the core's rule, drawn
    on a stream of item 98's own (its first spawned child), so that every item that names them names them alike. The
    same as item 98's."""
    if all(c.name for c in scene.curves):
        return
    rng = streams.mutator_values(scene.key, 98).spawn(1)[0]
    names = curve_names(NAME_FORMATS[int(rng.integers(len(NAME_FORMATS)))], len(scene.curves))
    for c in scene.curves:
        c.name = c.name or names[c.index]


def shows_legend(scene):
    return scene.spec.names == "legend" and scene.spec.legend is not None


def the_legend(axes):
    """The legend of the drawing, on the main axes or the twin the core put it on; None without one."""
    return next((a.get_legend() for a in axes.values() if a.get_legend() is not None), None)


def entries(scene):
    labels = [line.kw.get("label") for line in scene.spec.lines]
    return [str(label) for label in labels if label is not None and not str(label).startswith("_")]


def columns_that_fit(scene, fig, labels, legend_kw):
    """As many columns as fit 0.9 of the figure's width with the widest name, at the names' font size (the group's
    style, else the legend's), with the heading no wider; at most MAX_COLUMNS, then as few as give the same rows."""
    if not labels:
        return 1
    style = scene.texts.styles["curve names"].get("fontsize")
    size = FontProperties(size=style if style is not None else legend_kw.get("fontsize")).get_size_in_points()
    renderer = fig.canvas.get_renderer()

    def width(text, points):
        return Text(0, 0, text, fontsize=points, figure=fig).get_window_extent(renderer).width * 72 / fig.dpi

    widest = max(width(label, size) for label in labels)
    heading = legend_kw.get("title")
    title_size = style if style is not None else legend_kw.get("title_fontsize", size)
    room = 0.9 * fig.get_figwidth() * 72
    if heading and width(heading, FontProperties(size=title_size).get_size_in_points()) > room:
        return 1
    fit = int(room // (widest + SPACING_EM * size))
    k = max(1, min(len(labels), MAX_COLUMNS, fit))
    return math.ceil(len(labels) / math.ceil(len(labels) / k))


def text_box(artist, renderer):
    """A text's own box on the screen, display pixels, its place brought up to date first. The same as item 98's."""
    if hasattr(artist, "update_positions"):
        artist.update_positions(renderer)
    return Text.get_window_extent(artist, renderer)


def cell(scene, fig):
    """Left and right edges, display pixels, of the figure's part this plot is drawn in: the whole figure, or the
    column of its panel. The same as item 98's."""
    cols = scene.panels[0].grid[1] if len(scene.panels) > 1 else 1
    col = scene.panel % cols
    return fig.bbox.x0 + fig.bbox.width * col / cols, fig.bbox.x0 + fig.bbox.width * (col + 1) / cols


def fit_title(scene, fig, ax, reserved):
    """Wrap the title again (draw.wrap_title) for the axes tight_layout will leave once `reserved` pixels are kept right
    of them: centred on the axes, it must fit within twice the distance from their centre to the nearer edge of the
    figure (of its panel's column), and no wider than the core's wrap. The same as item 98's."""
    spec, title = scene.spec, ax.title
    if spec.title is None or not title.get_text():
        return
    renderer = fig.canvas.get_renderer()
    lo, hi = cell(scene, fig)
    pad = 1.08 * FontProperties(size=rcParams["font.size"]).get_size_in_points() * fig.dpi / 72  # tight_layout's
    ybox = ax.yaxis.get_tightbbox(renderer)
    left = lo + pad + (max(ax.bbox.x0 - ybox.x0, 0) if ybox is not None else 0)
    centre = (left + hi - pad - reserved) / 2
    width = min(2 * (min(centre - lo, hi - centre) - pad), WRAP_WIDTH * (hi - lo))

    def width_of(text):
        title.set_text(text)
        return title.get_window_extent(renderer).width

    title.set_text(wrap_title(spec.title.text(spec.numbers), width_of, width))
    scene.title_text = title.get_text()


def inside_figure(fig, boxes):
    """PlotFailed when a box [(name, Bbox)] leaves the figure."""
    for name, box in boxes:
        if (box.x0 < fig.bbox.x0 - TOLERANCE_PX or box.x1 > fig.bbox.x1 + TOLERANCE_PX
                or box.y0 < fig.bbox.y0 - TOLERANCE_PX or box.y1 > fig.bbox.y1 + TOLERANCE_PX):
            raise PlotFailed(f"legend place: the {name} right of the frame does not fit in the figure")


def apply(scene, m):
    name_unnamed(scene)
    place = m.draw("place")
    u, v = (float(m.rng.random()), float(m.rng.random())) if place == "inside" else (None, None)
    if place == "inside":
        m.record("at", [u, v])

    def plan(scene, fig, axes):
        if not shows_legend(scene):
            return
        legend = scene.spec.legend
        scene.spec.corners_taken.discard(legend.get("loc"))
        corner = ""
        if place == "inside":
            corner = ("upper " if v >= 0.5 else "lower ") + ("left" if u < 0.5 else "right")
            scene.spec.corners_taken.add(corner)
        elif place == "outside right":
            legend.update(loc="center left", bbox_to_anchor=(1, 0.5))
        else:
            legend.update(loc="upper center", ncols=columns_that_fit(scene, fig, entries(scene), legend))
        scene.layout["corner"] = corner

    def inside(scene, fig, axes):
        legend = the_legend(axes)
        if legend is None:
            return
        ab = axes["main"].bbox
        box = legend.get_window_extent(fig.canvas.get_renderer())
        w, h = box.width / ab.width, box.height / ab.height
        legend.set_loc((PAD + u * max(1 - w - 2 * PAD, 0), PAD + v * max(1 - h - 2 * PAD, 0)))

    def below(scene, fig, axes):
        ax, legend = axes["main"], the_legend(axes)
        if legend is None:
            return
        axis = ax.xaxis.get_tightbbox(fig.canvas.get_renderer())
        under = GAP_PT + (0 if axis is None else max(ax.bbox.y0 - axis.y0, 0) * 72 / fig.dpi)
        legend.set_bbox_to_anchor((0.5, 0), transform=ax.transAxes + ScaledTranslation(0, -under / 72,
                                                                                        fig.dpi_scale_trans))

    def right(scene, fig, axes):
        legend = the_legend(axes)
        if legend is not None:
            reserved = legend.get_window_extent(fig.canvas.get_renderer()).x1 - axes["main"].bbox.x1
            fit_title(scene, fig, axes["main"], reserved)

    def right_fits(scene, fig, axes):
        legend, renderer = the_legend(axes), fig.canvas.get_renderer()
        if legend is not None:
            title = [("title", text_box(axes["main"].title, renderer))] if axes["main"].get_title() else []
            inside_figure(fig, [("legend", legend.get_window_extent(renderer))] + title)

    scene.on("draw_axes", plan)
    if place == "inside":
        scene.on("draw_curves", inside)
        scene.on("draw_final", inside)  # the axes changed size: whole inside again
    elif place == "below":
        scene.on("draw_labels", below)  # the axis label is set; tight_layout then keeps room for the legend
    else:
        scene.on("draw_labels", right)  # the title is set; tight_layout then keeps room for both
        scene.on("draw_final", right_fits)


MUTATOR = Mutator(
    number=103, key="legend-place", stage="layout", title="Place of the legend", apply=apply,
    params={"place": Choice(PLACES)},
)
