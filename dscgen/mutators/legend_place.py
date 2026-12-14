"""Item 72, legend-place: with a legend (a lone curve's too, named first in one of the core's formats, as item 67 names
it, unless another item has), the legend stands inside the frame at a random place (its lower left corner at shares
u, v of the room the frame leaves, set again after tight_layout so it stays whole inside), right of the frame (the
title then wrapped again to fit beside it), or under the x axis and its label in as many columns as fit the panel,
counted at the names' font size, the heading's width included. The corner it took in the core's rule is given back;
inside, the corner nearest to it is marked taken for other corner texts. A legend or title right of the frame that
still leaves the figure fails the plot (PlotFailed). With auto, keep the core layout and try to clear the
curves during the final readability pass."""
from ..names import name_unnamed, text_box, cell, fit_title, the_legend
import math

from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.font_manager import FontProperties
from matplotlib.offsetbox import VPacker
from matplotlib.text import Text
from matplotlib.transforms import ScaledTranslation

from ..mutator import Mutator
from ..params import Choice
from ..scene import PlotFailed

PLACES = ("inside", "outside right", "below", "auto")
PAD = 0.01          # inside: share of the frame kept free between the legend and the frame
GAP_PT = 2.0        # below: between the x axis label and the legend's box
MAX_COLUMNS = 6
SPACING_EM = 2.0 + 0.8 + 2.0  # matplotlib's handle length, handle-text pad and column spacing, in font sizes
TOLERANCE_PX = 0.5


def shows_legend(scene):
    return scene.spec.names == "legend" and scene.spec.legend is not None


def entries(scene):
    labels = [line.kw.get("label") for line in scene.spec.lines]
    return [str(label) for label in labels if label is not None and not str(label).startswith("_")]


def columns_that_fit(scene, fig, labels, legend_kw):
    """As many columns as fit 0.9 of the panel's width with the widest name, at the names' font size (the group's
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
    left, right = cell(scene, fig)
    room = 0.9 * (right - left) * 72 / fig.dpi
    if heading and width(heading, FontProperties(size=title_size).get_size_in_points()) > room:
        return 1
    fit = int(room // (widest + SPACING_EM * size))
    k = max(1, min(len(labels), MAX_COLUMNS, fit))
    return math.ceil(len(labels) / math.ceil(len(labels) / k))


def fit_inside_columns(legend, frame, fig, dpi):
    """Keep the original handles and text artists, including their styles and curve ownership."""
    screen, saved = fig.canvas.get_renderer(), RendererAgg(1, 1, dpi)

    def dimensions():
        sizes = []
        for renderer in (screen, saved):
            box = legend.get_window_extent(renderer)
            scale = renderer.dpi / fig.dpi
            sizes.append((box.width / (frame.width * scale), box.height / (frame.height * scale)))
        return sizes if max(max(size) for size in sizes) <= 1 - 2 * PAD else None

    if sizes := dimensions():
        return sizes
    # Matplotlib's set_ncols does not repack an existing legend. Rearrange its rows in column-major order.
    columns = legend._legend_handle_box.get_children()
    rows = [row for column in columns for row in column.get_children()]
    for count in range(2, len(rows) + 1):
        first = columns[0]
        size, extra = divmod(len(rows), count)
        cuts = [i * size + min(extra, i) for i in range(count + 1)]
        columns[:] = [VPacker(pad=first.pad, sep=first.sep, align=first.align, children=rows[a:b])
                      for a, b in zip(cuts, cuts[1:])]
        for column in columns:
            column.set_figure(fig)
            column.axes = legend.axes
        legend.set_ncols(count)
        if sizes := dimensions():
            return sizes
    raise PlotFailed("legend place: no column count fits the legend inside the frame")


def inside_figure(fig, boxes):
    """PlotFailed when a box [(name, Bbox)] leaves the figure."""
    for name, box in boxes:
        if (box.x0 < fig.bbox.x0 - TOLERANCE_PX or box.x1 > fig.bbox.x1 + TOLERANCE_PX
                or box.y0 < fig.bbox.y0 - TOLERANCE_PX or box.y1 > fig.bbox.y1 + TOLERANCE_PX):
            raise PlotFailed(f"legend place: the {name} right of the frame does not fit in the figure")


def apply(scene, m):
    place = m.draw("place")
    if place == "auto":
        return  # Keep the ordinary legend and its corner until the final geometry is known.
    name_unnamed(scene)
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

    def inside(scene, fig, axes, final=False):
        legend = the_legend(axes)
        if legend is None:
            return
        ab = axes["main"].bbox
        if final:
            (w, h), (out_w, out_h) = fit_inside_columns(legend, ab, fig, scene.spec.dpi)
        else:
            box = legend.get_window_extent(fig.canvas.get_renderer())
            w, h = box.width / ab.width, box.height / ab.height
        x, y = PAD + u * max(1 - w - 2 * PAD, 0), PAD + v * max(1 - h - 2 * PAD, 0)
        if final:
            x, y = min(x, 1 - out_w - PAD), min(y, 1 - out_h - PAD)
        legend.set_loc((x, y))

    def below(scene, fig, axes):
        ax, legend = axes["main"], the_legend(axes)
        if legend is None:
            return
        renderer = fig.canvas.get_renderer()
        axis = ax.xaxis.get_tightbbox(renderer)
        low = ax.bbox.y0 if axis is None else min(axis.y0, ax.bbox.y0)
        half = legend.get_window_extent(renderer).width / 2
        center = (ax.bbox.x0 + ax.bbox.x1) / 2
        legend_texts = legend.get_texts()
        for group in ("other", "corner texts", "curve names", "event texts"):
            for artist in scene.texts.artists(group):
                if artist in legend_texts or not artist.get_visible() or not artist.get_text():
                    continue
                if artist.get_window_extent(renderer).bounds == (0.0, 0.0, 1.0, 1.0):
                    continue  # clipped annotations have no drawn text
                box = text_box(artist, renderer)
                if box.y0 < ax.bbox.y0 and box.x0 < center + half and box.x1 > center - half:
                    low = min(low, box.y0)
        under = GAP_PT + (ax.bbox.y0 - low) * 72 / fig.dpi
        legend.set_bbox_to_anchor((0.5, 0), transform=ax.transAxes + ScaledTranslation(0, -under / 72,
                                                                                        fig.dpi_scale_trans))

    def right(scene, fig, axes):
        legend = the_legend(axes)
        if legend is not None:
            reserved = legend.get_window_extent(fig.canvas.get_renderer()).x1 - axes["main"].bbox.x1
            fit_title(scene, fig, axes["main"], reserved)
            if len(axes) > 1:
                scene.on("draw_layout", beyond_scales)

    def beyond_scales(scene, fig, axes):
        ax = axes["main"]
        renderer = fig.canvas.get_renderer()
        boxes = [a.yaxis.get_tightbbox(renderer) for a in axes.values() if a.get_visible() and a.axison]
        far = max((b.x1 for b in boxes if b is not None), default=ax.bbox.x1)
        if far > ax.bbox.x1:
            shift = (far - ax.bbox.x1) / fig.dpi
            the_legend(axes).set_bbox_to_anchor((1, 0.5), transform=ax.transAxes + ScaledTranslation(
                shift, 0, fig.dpi_scale_trans))

    def right_fits(scene, fig, axes):
        legend, renderer = the_legend(axes), fig.canvas.get_renderer()
        if legend is not None:
            title = [("title", text_box(axes["main"].title, renderer))] if axes["main"].get_title() else []
            inside_figure(fig, [("legend", legend.get_window_extent(renderer))] + title)

    scene.on("draw_axes", plan)
    if place == "inside":
        scene.on("draw_curves", inside)
        scene.on("draw_final", lambda scene, fig, axes: inside(scene, fig, axes, final=True))
    elif place == "below":
        scene.on("draw_labels", below)  # the axis label is set; tight_layout then keeps room for the legend
        scene.on("draw_layout", below)  # label distance can change after tight_layout
    else:
        # Register after 35 has queued its label and outward spine adjustment.
        scene.on("draw_curves", lambda scene, fig, axes: scene.on("draw_labels", right))
        scene.on("draw_final", right_fits)


MUTATOR = Mutator(
    number=72, _stream_id=103, key="legend-place", stage="layout", title="Place of the legend", apply=apply,
    params={"place": Choice(PLACES)},
)
