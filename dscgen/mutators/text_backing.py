"""Item 74, text-backing: a white box of density α, drawn from [A, B], lies under the legend and under every
registered text inside the axes (scene.texts, every group); α is the box's opacity (0: clear, 1: white). Inside means
the text's centre, at its place after the final layout, lies in the box of an axes of the plot (insets and right axes
included); texts outside the frame (axis labels, tick numbers, the title) get none. A text's box is its own extent
(pad 0), so the boxes are what the core's covered flags count; a text that already has a frame keeps its edge and takes
the white face. The legend uses matplotlib's framealpha unless item 73 controls the edge, in which case only the
white face takes the density. It is one look for every panel of a figure (shared). The boxes are put in after the
layout, once every other text is placed."""
from matplotlib.text import Text

from ..mutator import Mutator
from ..params import FloatRange
from ..texts import GROUPS


def inside_texts(scene, fig):
    """The registered texts (every group of scene.texts) with something to show whose centre, at its place after the
    final layout, lies inside an axes of the scene; without the legends' own names."""
    renderer = fig.canvas.get_renderer()
    # Axis labels and scientific offsets retain display coordinates from the last layout/draw.
    # Measuring the axes refreshes these positions without another layout or rendering pass.
    for ax in scene.axes.values():
        ax.xaxis.get_tightbbox(renderer)
        ax.yaxis.get_tightbbox(renderer)
    frames = [a.get_window_extent(renderer) for a in scene.axes.values()]
    legends = [a.get_legend() for a in scene.axes.values() if a.get_legend() is not None]
    found, seen = [], {id(t) for legend in legends for t in legend.get_texts()}
    for t in [t for g in GROUPS for t in scene.texts.artists(g)]:
        if id(t) in seen or not t.get_visible() or not t.get_text():
            continue
        seen.add(id(t))
        if hasattr(t, "update_positions"):  # an annotation keeps its place from before the layout until updated
            t.update_positions(renderer)
        box = Text.get_window_extent(t, renderer)  # the text, without an annotation's arrow
        x, y = (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2
        if any(f.x0 <= x <= f.x1 and f.y0 <= y <= f.y1 for f in frames):
            found.append(t)
    return found


def back(scene, fig, density):
    """The white boxes under the legends and the texts inside the axes."""
    for a in scene.axes.values():
        legend = a.get_legend()
        if legend is not None:
            frame = legend.get_frame()
            if "legend-frame" in scene.applied_keys:
                if not frame.get_visible():  # item 73's "none" hides both the edge and the face
                    frame.set_edgecolor("none")
                    frame.set_visible(True)
                frame.set_alpha(None)
                frame.set_facecolor((1, 1, 1, density))
            else:
                frame.set_facecolor("white")
                frame.set_alpha(density)
    for t in inside_texts(scene, fig):
        patch = t.get_bbox_patch()
        if patch is None:
            t.set_bbox({"boxstyle": "square,pad=0", "facecolor": (1, 1, 1, density), "edgecolor": "none"})
        else:
            patch.set_alpha(None)
            patch.set_facecolor((1, 1, 1, density))


def apply(scene, m):
    density = m.draw("density")
    # draw_final hooks run in the order they were registered: registered from draw_labels, this one comes after those
    # every mutator registered before the drawing, so the texts they place at draw_final are there too
    scene.on("draw_labels", lambda scene, fig, axes: scene.on("draw_final",
                                                              lambda scene, fig, axes: back(scene, fig, density)))


MUTATOR = Mutator(
    number=74, _stream_id=106, key="text-backing", stage="draw", title="Box under texts", apply=apply, shared=True,
    params={"density": FloatRange(lo=0, hi=1)},
)
