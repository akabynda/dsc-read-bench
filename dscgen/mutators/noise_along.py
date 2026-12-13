"""Item 19, noise-along: from a random place of the window the noise becomes stronger or weaker, by a factor from [A, B],
over a smooth transition of a random length. The curve's noise model is wrapped, so the factor multiplies whatever noise
the curve has (the generator's, or the grain of item 20, which is built under it). The place counts in the order of
recording: from the window's left edge on heating, from its right (hot) edge on cooling. The direction is read when the
noise is made, after every curve-stage mutator has run."""
import numpy as np

from ..mutator import Mutator
from ..params import FloatRange


def transition(x, start, length):
    """S(x): 0 before `start`, 1 after start + length, rising by 3u² − 2u³ between (zero slope at both ends)."""
    u = np.clip((np.asarray(x, float) - start) / length, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def envelope(T, window_start, width, place, length, factor, direction="heating"):
    """The multiplier of the noise sd, 1 + (factor − 1)·S, at temperatures T. S runs along the recording: its distance
    from the recording's start is T − window_start on heating and window_start + width − T on cooling; the transition
    starts at place·width from there and lasts length·width."""
    x = np.asarray(T, float) - window_start
    if direction == "cooling":
        x = width - x
    return 1 + (factor - 1) * transition(x, place * width, length * width)


def apply(scene, m):
    w = scene.window
    for c in scene.curves:
        factor, length = m.draw("factor"), m.draw("length")
        place = float(m.rng.uniform(0, 1))  # in shares of the window width, from the start of the recording
        m.record("place", place)

        def wrapped(old, c=c, start=w.start, width=w.width, place=place, length=length, factor=factor):
            def model(T, sd, rng):
                return old(T, sd, rng) * envelope(T, start, width, place, length, factor, c.direction)
            return model

        c.noise_model = wrapped(c.noise_model)


MUTATOR = Mutator(
    number=19, _stream_id=24, key="noise-along", stage="curve", title="Noise changes along the curve", apply=apply,
    params={"factor": FloatRange(lo=0, lo_open=True),
            "length": FloatRange(lo=0, hi=1, lo_open=True, hi_open=True)},
)
