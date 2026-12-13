"""Item 115, dpi: the picture is shrunk by a factor and then brought back to its size or left small. Image stage, step
`resolution`. Pillow's bicubic resize averages over the shrunk pixels; the recorded points scale with the picture and
return to their places when it is restored."""
from ..mutator import Mutator
from ..params import Choice, FloatRange


def apply(scene, m):
    factor, size = m.draw("factor"), m.draw("size")
    w, h = scene.image.size
    scene.image.resize((max(1, round(w / factor)), max(1, round(h / factor))))
    if size == "restored":
        scene.image.resize((w, h))


MUTATOR = Mutator(
    number=115, _stream_id=151, key="dpi", stage="image", image_step="resolution", title="Loss of sharpness",
    apply=apply,
    params={"factor": FloatRange(lo=1, lo_open=True), "size": Choice(("restored", "small"))},
)
