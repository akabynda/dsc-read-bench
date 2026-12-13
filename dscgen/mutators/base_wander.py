"""Item 13, base-wander: a smooth random line is added to each curve: independent normal numbers every dx kelvin,
smoothed by a Gaussian of standard deviation L·W (dx = 0.1 K, finer for short smoothing, at least 0.01 K) (W the
window's width), then shifted to zero mean over the window and stretched to a range of 1 from lowest to highest point
inside it, times Γ·h (h the height of the curve's highest event). Γ and L are drawn for each curve."""
import numpy as np
from scipy.signal import fftconvolve

from ..mutator import Mutator
from ..params import FloatRange

CUT = 4.0   # the Gaussian kernel is cut at this many standard deviations


class Wander:
    """The line on a grid dx apart (0.1 K, finer when the smoothing is short, at least 0.01 K) covering the window and
    the kernel's reach on both sides; a baseline part: T -> W/g by linear interpolation."""

    def __init__(self, rng, start, width, length, amplitude):
        sigma = length * width
        dx = max(0.01, min(0.1, sigma / 5))  # not finer than the truth grid, so a tiny length stays cheap
        half = int(np.ceil(CUT * sigma / dx))
        n = int(round(width / dx)) + 1
        white = rng.normal(size=n + 2 * half)
        kernel = np.exp(-0.5 * (np.arange(-half, half + 1) * dx / sigma) ** 2)
        smooth = fftconvolve(white, kernel / kernel.sum(), mode="valid")  # n points: the window's
        smooth = (smooth - smooth.mean()) / (smooth.max() - smooth.min())
        self.grid = start + dx * np.arange(n)
        self.values = amplitude * smooth
        self.amplitude = amplitude

    def __call__(self, T):
        return np.interp(T, self.grid, self.values)


def apply(scene, m):
    w = scene.window
    for c in scene.curves:
        span = m.draw("span", into=c)
        length = m.draw("length", into=c)
        c.baseline_parts.append(Wander(m.rng, w.start, w.width, length, span * c.highest.height))


MUTATOR = Mutator(
    number=13, _stream_id=17, key="base-wander", stage="curve", title="Wandering baseline", apply=apply,
    params={"span": FloatRange(lo=0, hi=1, lo_open=True, hi_open=True),
            "length": FloatRange(lo=0, hi=1, lo_open=True)},
)
