"""Item 88, sample-name: a sample's name, a word drawn from the shared list words.substances, is written in a corner
inside the axes (one not taken by another text block, else any, at random) or outside over the axes, framed or not.
Outside it stands at the axes' left edge on the title's line (matplotlib's left title, which keeps clear of the y
axis's offset text); where that line has no room beside the title, or the exo note stands above the y axis, it goes
on a line of its own just over the title."""
from matplotlib.text import Text

from ..mutator import Mutator
from ..params import Choice
from ..texts import free_corner, text_in_corner

PLACES = ("corner inside", "outside top")
FRAME = {"boxstyle": "square,pad=0.3", "facecolor": "none", "edgecolor": "black", "linewidth": 0.8}
FRAME_PAD_PT = 3.0   # the frame's pad: 0.3 of the 10-point font
GAP_PT = 6.0         # between the name and the title on one line, or under it


def outside(scene, fig, ax, word, frame):
    """The name over the axes: on the title's line at the left edge when it fits beside the title, else over it."""
    kw = {"bbox": dict(FRAME)} if frame else {}
    size = scene.spec.title_kw.get("fontsize")
    renderer = fig.canvas.get_renderer()
    probe = Text(0, 0, word, fontsize=size, figure=fig)
    width = probe.get_window_extent(renderer).width + (2 * FRAME_PAD_PT * fig.dpi / 72 if frame else 0)
    gap = GAP_PT * fig.dpi / 72
    title = ax.title
    beside = not title.get_text() or ax.get_window_extent(renderer).x0 + width + gap <= title.get_window_extent(
        renderer).x0
    exo = scene.spec.exo
    if beside and not (exo is not None and exo.place == "above"):
        return ax.set_title(word, loc="left", fontsize=size, **kw), "title line"
    lift = 2.0 + (FRAME_PAD_PT if frame else 0)
    artist = ax.annotate(word, xy=(0, 1), xycoords=("axes fraction", title), xytext=(0, lift),
                         textcoords="offset points", ha="left", va="bottom", annotation_clip=False, fontsize=size, **kw)
    return artist, "over the title"


def apply(scene, m):
    words = scene.cfg.words["substances"]
    word = words[int(m.rng.integers(len(words)))]
    m.record("name", word)
    where, frame = m.draw("place"), m.draw("frame") == "yes"
    owner = scene.curves[0] if len(scene.curves) == 1 else None  # several curves: the plot's name, no one curve's

    def corner(scene, fig, axes):
        at = free_corner(scene, m.rng)
        text_in_corner(scene, word, at, curve=owner, **({"bbox": dict(FRAME)} if frame else {}))
        m.record("corner", at)

    def over(scene, fig, axes):
        artist, line = outside(scene, fig, axes["main"], word, frame)
        scene.texts.add("other", artist, owner)
        m.record("line", line)

    if where == "corner inside":
        scene.on("draw_curves", corner)
    else:
        scene.on("draw_labels", over)


MUTATOR = Mutator(
    number=88, _stream_id=122, key="sample-name", stage="draw", title="Sample name", apply=apply,
    params={"place": Choice(PLACES), "frame": Choice(("yes", "no"))},
)
