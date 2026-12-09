"""Item 104, legend-frame: with a legend (a lone curve's too, named first in one of the core's formats, as item 98 names
it, unless another item has), its frame (matplotlib's rounded light gray one in the base) is none, thin gray or thin
black, with square or rounded corners. The legend keywords are set when drawing starts, so that the final legend is
framed whatever placed it; once the legend exists, the frame's line width is set and the line made opaque: the
legend's framealpha (0.8) is the patch's alpha, which fades the line too, so the alpha is cleared and the face color
set back as it was, with its 0.8."""
from .. import streams
from ..mutator import Mutator
from ..params import Choice
from ..stages import NAME_FORMATS, curve_names

FRAMES = {"none": None, "thin gray": "#808080", "thin black": "#000000"}
CORNERS = ("square", "rounded")
WIDTH_PT = 0.8  # a thin frame, as thin as the axes' own frame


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


def the_legend(axes):
    """The legend of the drawing, on the main axes or the twin the core put it on; None without one."""
    return next((a.get_legend() for a in axes.values() if a.get_legend() is not None), None)


def apply(scene, m):
    name_unnamed(scene)
    frame, corners = m.draw("frame"), m.draw("corners")

    def keywords(scene, fig, axes):
        if scene.spec.names == "legend" and scene.spec.legend is not None:
            scene.spec.legend.update(frameon=frame != "none", fancybox=corners == "rounded")
            if FRAMES[frame] is not None:
                scene.spec.legend["edgecolor"] = FRAMES[frame]

    def line(scene, fig, axes):
        legend = the_legend(axes)
        if legend is not None and FRAMES[frame] is not None:
            patch = legend.get_frame()
            patch.set_linewidth(WIDTH_PT)
            face = patch.get_facecolor()  # with the legend's framealpha
            patch.set_alpha(None)         # the alpha would fade the line too
            patch.set_facecolor(face)     # the face as it was

    scene.on("draw_axes", keywords)
    scene.on("draw_curves", line)


MUTATOR = Mutator(
    number=104, key="legend-frame", stage="layout", title="Frame of the legend", apply=apply,
    params={"frame": Choice(tuple(FRAMES)), "corners": Choice(CORNERS)},
)
