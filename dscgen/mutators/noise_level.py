"""Item 18, noise-level: each curve's noise has the standard deviation sigma times the height of its highest event, sigma
drawn from [A, B] for each curve. Only the size of the noise changes, not its model (c.noise_model)."""
from ..mutator import Mutator
from ..params import FloatRange


def apply(scene, m):
    for c in scene.curves:
        # c.highest includes the event drawn only for the sizes (item 1, n = 0), as the base noise sizes do
        c.noise_sd = m.draw("sigma") * c.highest.height


MUTATOR = Mutator(
    number=18, _stream_id=23, key="noise-level", stage="curve", title="Noise level", apply=apply,
    params={"sigma": FloatRange(lo=0, hi=1, hi_open=True)},
)
