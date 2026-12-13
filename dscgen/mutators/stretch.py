"""Item 117, stretch: the width of the picture multiplied by a factor, the height kept; the letters are stretched with
it. Image stage, step `geometry`. The new width is rounded to whole pixels and the points scale by the exact ratio."""
from ..mutator import Mutator
from ..params import FloatRange


def apply(scene, m):
    factor = m.draw("factor")
    w, h = scene.image.size
    scene.image.resize((max(1, round(w * factor)), h))


MUTATOR = Mutator(
    number=117, _stream_id=153, key="stretch", stage="image", image_step="geometry", title="Stretched picture",
    apply=apply,
    params={"factor": FloatRange(lo=0, lo_open=True)},
)
