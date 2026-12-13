"""Item 78, panel-letter: each plot is marked with a random Latin letter, a different one for each panel of a figure,
in one form (a, (a), a), A) and at one place (inside the frame at its upper left, outside it at the upper left, under
the plot). Declared shared: every panel draws the same form, place and order of the letters from the plot's own
stream, and panel p takes the p-th letter of that order, so the letters of a figure differ. The letter is drawn in
bold at 12 pt, as in the item's pictures. Inside it is a corner text of the main axes (the core's text_in_corner, moved
past a legend in that corner); outside it starts at the left edge of the vertical axis's label, its top at the title's
top; under the plot it stands centered under the horizontal axis's label. The last two are anchored to those labels,
so they follow them as the layout moves them, and are in the layout's room."""
from ..mutator import Mutator
from ..params import Choice
from ..scene import PlotFailed
from ..texts import text_in_corner

LETTERS = "abcdefghijklmnopqrstuvwxyz"
FORMS = ("a", "(a)", "a)", "A")
PLACES = ("inside upper left", "outside upper left", "under the plot")
FONT = {"fontsize": 12, "fontweight": "bold"}  # as in the pictures (panel-letter_1.png, panel-letter_2.png)
UNDER_GAP_PT = 4.0  # between the horizontal axis's label and a letter under the plot


def written(letter, form):
    return {"a": letter, "(a)": f"({letter})", "a)": f"{letter})", "A": letter.upper()}[form]


def apply(scene, m):
    form, place = m.draw("form"), m.draw("place")
    order = m.rng.permutation(len(LETTERS))  # the same in every panel: the figure's letters, panel by panel
    if scene.panel >= len(LETTERS):
        raise PlotFailed(f"panel {scene.panel}: a figure has letters for {len(LETTERS)} panels")
    text = written(LETTERS[order[scene.panel]], form)
    m.record("text", text)

    def write(scene, fig, axes):
        main = axes["main"]
        if place == "inside upper left":
            text_in_corner(scene, text, "upper left", **FONT)
            return
        if place == "outside upper left":
            artist = main.annotate(text, xy=(0, 1), xycoords=(main.yaxis.label, main.title), ha="left", va="top",
                                   annotation_clip=False, **FONT)
        else:
            artist = main.annotate(text, xy=(0.5, 0), xycoords=main.xaxis.label, xytext=(0, -UNDER_GAP_PT),
                                   textcoords="offset points", ha="center", va="top", annotation_clip=False, **FONT)
        scene.texts.add("other", artist)
    scene.on("draw_labels", write)


MUTATOR = Mutator(
    number=78, _stream_id=110, key="panel-letter", stage="draw", title="Letter of the plot", apply=apply, shared=True,
    params={"form": Choice(FORMS), "place": Choice(PLACES)},
)
