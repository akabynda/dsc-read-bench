"""Item 121, jpeg: the image is saved as JPEG with a random quality from [A, B] instead of lossless PNG. No pixel moves,
so the recorded pixel points stay as they are."""
from ..mutator import Mutator
from ..params import IntRange


def apply(scene, m):
    scene.image.format = "jpeg"
    scene.image.save_kw = {"quality": m.draw("quality")}


MUTATOR = Mutator(
    number=121, _stream_id=160, key="jpeg", stage="image", title="JPEG compression", apply=apply, image_step="jpeg",
    params={"quality": IntRange(lo=1, hi=100)},
)
