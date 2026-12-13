"""Item 20, noise-grain: the noise's independent random numbers are smoothed by a Gaussian of random length (its full
width at half maximum, the generator's convention for widths) and scaled to keep their sd, so the noise comes out as
bumps. The curve's noise model is wrapped, and this mutator runs before item 19
(order 18.5) so that it sits under the change of strength along the curve, which multiplies the smoothed noise."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..mutator import Mutator
from ..params import FloatRange


def smooth_keeping_sd(white, sigma):
    """`white` smoothed by a Gaussian of standard deviation `sigma` samples, wrapping around the ends, and multiplied by
    the number that gives the same sd back: for independent numbers with sd s every output has the sd s·sqrt(sum h²),
    h the smoothing kernel (circular, so the same at every point), and the factor is 1 / sqrt(sum h²)."""
    if sigma <= 1e-3:
        return white
    n = white.size
    impulse = np.zeros(n)
    impulse[0] = 1.0
    h = gaussian_filter1d(impulse, sigma, mode="wrap")
    return gaussian_filter1d(white, sigma, mode="wrap") / np.sqrt(np.sum(h * h))


FWHM_PER_SD = 2 * np.sqrt(2 * np.log(2))  # full width at half maximum of a Gaussian, in standard deviations


def grain(old, fwhm_K):
    """A noise model: the old one smoothed by a Gaussian of full width at half maximum `fwhm_K` kelvin, in samples by the
    mean spacing of the recorded temperatures."""
    def model(T, sd, rng):
        spacing = (T[-1] - T[0]) / (T.size - 1)
        return smooth_keeping_sd(old(T, sd, rng), fwhm_K / FWHM_PER_SD / spacing)
    return model


def apply(scene, m):
    for c in scene.curves:
        length = m.draw("length")  # in shares of the window width
        c.noise_model = grain(c.noise_model, length * scene.window.width)


MUTATOR = Mutator(
    number=20, _stream_id=25, key="noise-grain", stage="curve", title="Grain of the noise", apply=apply, order=18.5,
    params={"length": FloatRange(lo=0, hi=1, lo_open=True, hi_open=True)},
)
