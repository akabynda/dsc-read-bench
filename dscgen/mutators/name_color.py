"""Item 71, name-color: texts that belong to a curve (scene.texts owners) are written in the curve's color or in black:
its names, wherever they stand (legend names and letters included), and the texts at its events, as the drawn choice
says. It runs at draw_final, when every text of every axes is drawn; texts without an owner are left as they are."""
from ..mutator import Mutator
from ..params import Choice

CHOICES = ("name", "event texts", "all")
COLORED = {"name": ("curve names",), "event texts": ("event texts",), "all": ("curve names", "event texts")}


def apply(scene, m):
    colored = COLORED[m.draw("colored")]

    def paint(scene, fig, axes):
        for group in ("curve names", "event texts"):
            for artist in scene.texts.artists(group):
                owner = scene.texts.owner(artist)[0]
                if owner is not None and scene.curves[owner].color:
                    artist.set_color(scene.curves[owner].color if group in colored else "black")
    scene.on("draw_final", paint)


MUTATOR = Mutator(
    number=71, _stream_id=102, key="name-color", stage="draw", title="Color of texts at curves", apply=apply,
    params={"colored": Choice(CHOICES)},
)
