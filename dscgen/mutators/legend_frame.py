"""Item 73, legend-frame: with a legend (a lone curve's too, named first in one of the core's formats, as item 67 names
it, unless another item has), its frame (matplotlib's rounded light gray one in the base) is none, thin gray or thin
black, with square or rounded corners. The legend keywords are set when drawing starts, so that the final legend is
framed whatever placed it; once the legend exists, the frame's line width is set and the line made opaque: the
legend's framealpha (0.8) is the patch's alpha, which fades the line too, so the alpha is cleared and the face color
set back as it was, with its 0.8."""
from ..names import name_unnamed, the_legend
from ..mutator import Mutator
from ..params import Choice

FRAMES = {"none": None, "thin gray": "#808080", "thin black": "#000000"}
CORNERS = ("square", "rounded")
WIDTH_PT = 0.8  # a thin frame, as thin as the axes' own frame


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
    number=73, _stream_id=104, key="legend-frame", stage="layout", title="Frame of the legend", apply=apply,
    params={"frame": Choice(tuple(FRAMES)), "corners": Choice(CORNERS)},
)
