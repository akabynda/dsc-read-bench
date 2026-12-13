"""Item 116, rotation: the whole picture turned by an angle in a random direction, the canvas enlarged so that nothing is
cut and the empty corners white. Image stage, step `geometry`. The core's `rotation` gives the matrix and the new size;
every recorded point is mapped with the picture."""
from ..image import rotation
from ..mutator import Mutator
from ..params import FloatRange


def apply(scene, m):
    angle = m.draw("angle")
    sign = 1 if m.rng.random() < 0.5 else -1  # counterclockwise (+) or clockwise (-)
    m.record("direction", "counterclockwise" if sign > 0 else "clockwise")
    matrix, size = rotation(scene.image.size, sign * angle)
    scene.image.affine(matrix, size)


MUTATOR = Mutator(
    number=116, _stream_id=152, key="rotation", stage="image", image_step="geometry", title="Rotation", apply=apply,
    params={"angle": FloatRange(lo=0, hi=45, hi_open=True)},
)
