"""Curve names, legend lookup and title space beside a list of names."""
from matplotlib import rcParams
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.font_manager import FontProperties
from matplotlib.text import Text

from . import streams
from .draw import WRAP_WIDTH, wrap_title
from .scene import PlotFailed
from .stages import NAME_FORMATS, curve_names


def auto_legend(scene):
    """Only item 72's actual draw can enable curve avoidance, including a draw from a mixed list."""
    run = scene.runs.get("legend-place")
    return run is not None and run.applied and run.values.get("place") == ["auto"]


def fixed_legend(scene):
    """An explicit location blocks the usual slides for letters, event labels and direction words."""
    run = scene.runs.get("legend-place")
    if run is None:
        return "legend-place" in getattr(scene, "applied_keys", ())
    return run.applied and not auto_legend(scene)


def name_unnamed(scene):
    """Curves without a name (a lone curve: the core names only several) get one in a format of the core's rule, drawn
    on a stream of item 67's own (its first spawned child), so that every item that names them names them alike."""
    if all(c.name for c in scene.curves):
        return
    from . import MUTATORS
    rng = streams.mutator_values(scene.key, MUTATORS["name-place"]._stream_id).spawn(1)[0]
    names = curve_names(NAME_FORMATS[int(rng.integers(len(NAME_FORMATS)))], len(scene.curves))
    for c in scene.curves:
        c.name = c.name or names[c.index]


def text_box(artist, renderer):
    """A text's own box on the screen, display pixels, its place brought up to date first (an annotation's text moves
    with its anchor only when it is drawn), without the line of an annotation."""
    if hasattr(artist, "update_positions"):
        artist.update_positions(renderer)
    return Text.get_window_extent(artist, renderer)


def cell(scene, fig):
    """Left and right edges, display pixels, of the figure's part this plot is drawn in: the whole figure, or the
    column of its panel."""
    cols = scene.panels[0].grid[1] if len(scene.panels) > 1 else 1
    col = scene.panel % cols
    return fig.bbox.x0 + fig.bbox.width * col / cols, fig.bbox.x0 + fig.bbox.width * (col + 1) / cols


def fit_title(scene, fig, ax, reserved):
    """Wrap the title again (draw.wrap_title) for the axes tight_layout will leave once `reserved` pixels are kept right
    of them: centred on the axes, it must fit within twice the distance from their centre to the nearer edge of the
    figure (of its panel's column), and no wider than the core's wrap."""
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


def fit_final_title(scene, fig, dpi):
    """Keep the saved title in its panel column. Rewrap within the allocated rows before shifting the centre."""
    ax = scene.axes["main"]
    title = ax.title
    if not title.get_text():
        return
    renderer = RendererAgg(1, 1, dpi)
    scale = dpi / fig.dpi
    lo, hi = (v * scale for v in cell(scene, fig))
    hi = min(hi, int(fig.bbox.width * scale))
    box = title.get_window_extent(renderer, dpi=dpi)
    if lo <= box.x0 and box.x1 <= hi:
        return
    original = title.get_text()
    centre = (box.x0 + box.x1) / 2
    if scene.spec.title is not None and scene.spec.title.wrap and original == scene.title_text:
        def width_of(text):
            title.set_text(text)
            return title.get_window_extent(renderer, dpi=dpi).width

        width = 2 * min(centre - lo, hi - centre) - width_of(",")
        wrapped = wrap_title(scene.spec.title.text(scene.spec.numbers), width_of, width)
        title.set_text(wrapped if wrapped.count("\n") <= original.count("\n") else original)
        box = title.get_window_extent(renderer, dpi=dpi)
    if box.width > hi - lo:
        raise PlotFailed(f"panel {scene.panel}: the title does not fit its column at {dpi} dpi")
    shift = max(lo - box.x0, min(0, hi - box.x1))
    if shift:
        title.set_x(title.get_position()[0] + shift / (ax.bbox.width * scale))
    scene.title_text = title.get_text()


def the_legend(axes):
    """The legend of the drawing, on the main axes or the twin the core put it on; None without one."""
    return next((a.get_legend() for a in axes.values() if a.get_legend() is not None), None)
