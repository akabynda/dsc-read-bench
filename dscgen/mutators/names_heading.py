"""Item 101, names-heading: a heading over the list of curve names, a lone curve's too (named first in one of the core's
formats, as item 98 names it, unless another item has), drawn from the list for the kind of names that item 99 drew
(the core's names, Curve 1, Sample A or 1, count as words). It is the legend's title when the names are in a legend,
and a text over the highest name when item 98 puts them right of the frame; then the title is wrapped again to fit
beside them, and a heading or title that still leaves the figure fails the plot (PlotFailed). Names placed one by one
at the curves get none. The heading is a text of the group "curve names" without an owner."""
from matplotlib import rcParams
from matplotlib.font_manager import FontProperties
from matplotlib.text import Text

from .. import streams
from ..draw import WRAP_WIDTH, wrap_title
from ..mutator import Mutator
from ..params import Choice
from ..scene import PlotFailed
from ..stages import NAME_FORMATS, curve_names

GROUPS = {"letter": "words", "number": "words", "substance": "words", "composition": "composition", "time": "time"}
GAP_PT = 2.0  # between the heading and the name under it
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


def drawn_value(scene, key, name):
    """A value another mutator drew for this plot, or None when it is off or not applied."""
    run = scene.runs.get(key)
    return run.values[name][0] if run is not None and run.applied and name in run.values else None


def text_box(artist, renderer):
    """A text's own box on the screen, display pixels, its place brought up to date first (an annotation's text moves
    with its anchor only when it is drawn). The same as item 98's."""
    if hasattr(artist, "update_positions"):
        artist.update_positions(renderer)
    return Text.get_window_extent(artist, renderer)


def heading_over(fig, heading, names):
    """Put the heading over the highest name on the screen: at its anchor, its half height and a gap higher."""
    r = fig.canvas.get_renderer()
    top = max(names, key=lambda a: text_box(a, r).y1)
    half = text_box(top, r).height / 2 * 72 / fig.dpi
    heading.xy = top.xy
    heading.xyann = (top.xyann[0], top.xyann[1] + half + GAP_PT)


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


def inside_figure(fig, texts):
    """PlotFailed when a text leaves the figure."""
    renderer = fig.canvas.get_renderer()
    for text in texts:
        box = text_box(text, renderer)
        if (box.x0 < fig.bbox.x0 - TOLERANCE_PX or box.x1 > fig.bbox.x1 + TOLERANCE_PX
                or box.y0 < fig.bbox.y0 - TOLERANCE_PX or box.y1 > fig.bbox.y1 + TOLERANCE_PX):
            raise PlotFailed(f"names heading: {text.get_text()!r} does not fit in the figure")


def the_legend(axes):
    """The legend of the drawing, on the main axes or the twin the core put it on; None without one."""
    return next((a.get_legend() for a in axes.values() if a.get_legend() is not None), None)


def apply(scene, m):
    name_unnamed(scene)
    heading = m.draw(GROUPS[drawn_value(scene, "name-text", "kind") or "letter"])

    def in_legend(scene, fig, axes):
        if scene.spec.names == "legend" and scene.spec.legend is not None:
            scene.spec.legend.update(title=heading, title_fontsize=scene.spec.legend.get("fontsize"))

    def legend_title(scene, fig, axes):
        legend = the_legend(axes)
        if legend is not None and legend.get_title().get_text() == heading:
            scene.texts.add("curve names", legend.get_title())

    scene.on("draw_axes", in_legend)
    scene.on("draw_curves", legend_title)
    if drawn_value(scene, "name-place", "place") == "outside right":
        placed = []

        def put(scene, fig, axes):
            names = [a for a in scene.texts.artists("curve names") if scene.texts.owner(a)[0] is not None]
            if not names:
                return
            ax = axes[scene.curves[scene.texts.owner(names[0])[0]].axes_name]
            text = ax.annotate(heading, xy=names[0].xy, xycoords=("axes fraction", "data"), xytext=(0, 0),
                               textcoords="offset points", ha="left", va="bottom", annotation_clip=False)
            if scene.texts.styles["curve names"]:
                text.set(**scene.texts.styles["curve names"])
            placed.append((scene.texts.add("curve names", text), names))
            heading_over(fig, text, names)
            renderer = fig.canvas.get_renderer()
            main = axes["main"]
            fit_title(scene, fig, main, max(text_box(a, renderer).x1 for a in [text, *names]) - main.bbox.x1)

        def again(scene, fig, axes):
            for text, names in placed:  # the names were moved apart again after tight_layout
                heading_over(fig, text, names)
                inside_figure(fig, [text] + ([axes["main"].title] if axes["main"].get_title() else []))
        scene.on("draw_labels", put)
        scene.on("draw_final", again)


MUTATOR = Mutator(
    number=101, key="names-heading", stage="layout", title="Heading over the curve names", apply=apply,
    params={"words": Choice(("Sample", "Samples")), "composition": Choice(("Composition", "Content")),
            "time": Choice(("Time", "Milling time"))},
)
