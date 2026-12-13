"""Item 76, neighbour: another picture drawn by the program beside the plot: a spectrum with narrow peaks on its own
axes, a grainy grey field, or a scheme of boxes and arrows. Image stage, step `neighbour`: the image grows on one side
and the picture is pasted there, so every recorded point moves with the plot and the picture has no label rows."""
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, Rectangle
from PIL import Image
from scipy.ndimage import gaussian_filter

from ..feasible import bounded, draw_from
from ..mutator import Mutator
from ..params import Choice, FloatRange
from ..scene import PlotFailed

DPI = 150


def _figure(nw, nh):
    """An empty figure of exactly nw × nh pixels (half a pixel more, so that truncation keeps nw and nh)."""
    fig = Figure(figsize=((nw + 0.5) / DPI, (nh + 0.5) / DPI), dpi=DPI)
    FigureCanvasAgg(fig)
    return fig


def _raster(fig, nw, nh):
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:nh, :nw].copy())


def spectrum_data(rng):
    """2θ in degrees and intensity: narrow Gaussian peaks (sd 0.08 to 0.2 degrees on a 35 degree axis) on a noisy
    flat line."""
    x = np.linspace(5, 40, 1400)
    y = np.zeros_like(x)
    for c, h, w in zip(rng.uniform(6, 39, rng.integers(8, 17)), rng.uniform(0.1, 1.0, 16), rng.uniform(0.08, 0.2, 16)):
        y += h * np.exp(-0.5 * ((x - c) / w) ** 2)
    return x, y + rng.normal(0, 0.01, x.size)


def _fit_spectrum(fig, ax, nw, nh):
    """Move axes edges inward until rendered labels and ticks fit the exact output raster."""
    for _ in range(12):
        fig.canvas.draw()
        box = ax.get_tightbbox(fig.canvas.get_renderer())
        if 0 <= box.x0 and box.x1 <= nw and 0 <= box.y0 and box.y1 <= nh:
            return
        # A pixel of spare room avoids cutting antialiased ink at the corrected edge.
        left, bottom, right, top = np.maximum([1 - box.x0, 1 - box.y0, box.x1 - nw + 1,
                                              box.y1 - nh + 1], 0)
        x0, y0, x1, y1 = ax.bbox.extents + [left, bottom, -right, -top]
        if x1 - x0 < 1 or y1 - y0 < 1:
            break
        # _figure's extra half pixel is not part of the saved raster.
        fw, fh = fig.bbox.size
        ax.set_position([x0 / fw, y0 / fh, (x1 - x0) / fw, (y1 - y0) / fh])
    raise PlotFailed(f"neighbour: spectrum labels and ticks cannot fit in {nw} x {nh} pixels")


def spectrum(rng, nw, nh):
    """The spectrum on axes of its own (2θ and intensity), a black line."""
    x, y = spectrum_data(rng)
    fig = _figure(nw, nh)
    fs = min(10.0, max(4.0, 10 * min(nw, nh) / 450))  # points: the plot's 10, smaller in a small picture
    px = fs * DPI / 72
    left, bottom, edge = 3.4 * px, 3.0 * px, 0.8 * px
    ax = fig.add_axes([min(left / nw, 0.45), min(bottom / nh, 0.45), max(1 - (left + edge) / nw, 0.1),
                       max(1 - (bottom + edge) / nh, 0.1)])
    ax.plot(x, y, color="black", lw=0.8)
    ax.set_xlabel("2θ (°)", fontsize=fs)
    ax.set_ylabel("Intensity (a.u.)", fontsize=fs)
    ax.tick_params(labelsize=fs * 0.9)
    _fit_spectrum(fig, ax, nw, nh)
    return _raster(fig, nw, nh)


def grain(rng, nw, nh):
    """A grey field: smoothed noise around a mid grey, with a slow gradient."""
    field = gaussian_filter(rng.normal(0, 1, (nh, nw)), 0.8)
    field = field / field.std()
    gy, gx = np.mgrid[0:nh, 0:nw] / max(nw, nh)
    a, b = rng.uniform(-30, 30, 2)
    return Image.fromarray(np.clip(150 + 38 * field + a * gx + b * gy, 0, 255).astype(np.uint8)).convert("RGBA")


def scheme(rng, nw, nh):
    """Three to six boxes in the cells of a grid, joined by arrows in order."""
    cols = 2 if nw < 1.2 * nh else 3
    rows = 3 if nh >= 0.8 * nw else 2
    n = int(min(cols * rows, rng.integers(3, 7)))
    fig = _figure(nw, nh)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, nw)
    ax.set_ylim(nh, 0)
    ax.axis("off")
    boxes = []
    for k in range(n):
        r, c = divmod(k, cols)
        cw, ch = nw / cols, nh / rows
        w, h = cw * rng.uniform(0.5, 0.7), ch * rng.uniform(0.4, 0.6)
        x0, y0 = c * cw + (cw - w) / 2, r * ch + (ch - h) / 2
        box = Rectangle((x0, y0), w, h, fill=False, ec="black", lw=1.2)
        ax.add_patch(box)
        boxes.append((box, (x0 + w / 2, y0 + h / 2)))
    for (a, pa), (b, pb) in zip(boxes, boxes[1:]):
        ax.add_patch(FancyArrowPatch(pa, pb, arrowstyle="-|>", mutation_scale=10, lw=1.2, color="black",
                                     patchA=a, patchB=b, shrinkA=0, shrinkB=0))
    return _raster(fig, nw, nh)


PICTURES = {"spectrum": spectrum, "grainy field": grain, "scheme": scheme}


def apply(scene, m):
    w, h = scene.image.size
    scale = {"left": w, "right": w, "top": h, "bottom": h}
    largest = m.settings["size"][1]
    sides = [s for s in m.settings["side"] if round(largest * scale[s]) > 0]
    if not sides:
        raise PlotFailed(f"neighbour: size {largest:g} rounds to zero pixels on {m.settings['side']} for {w} x {h}")
    if sides != m.settings["side"]:
        m.record("available_sides", sides)
    kind, side = m.draw("picture"), draw_from(m, "side", sides)
    size = bounded(scene, m, "size", lambda x: round(x * scale[side]) > 0,
                   "Keep at least one pixel after rounding", lower=True, side=side, pixels=scale[side])
    nw, nh = (round(size * w), h) if side in ("left", "right") else (w, round(size * h))
    picture = PICTURES[kind](m.rng, nw, nh)
    pads = {"left": (nw, 0, 0, 0), "right": (0, 0, nw, 0), "top": (0, nh, 0, 0), "bottom": (0, 0, 0, nh)}[side]
    at = {"left": (0, 0), "right": (w, 0), "top": (0, 0), "bottom": (0, h)}[side]
    scene.image.pad(*pads)

    def paste(im):
        im = im.copy()
        im.paste(picture.convert(im.mode), at)
        return im
    scene.image.transform(paste, None)


MUTATOR = Mutator(
    number=76, _stream_id=108, key="neighbour", stage="image", image_step="neighbour",
    title="A picture of another kind beside the plot", apply=apply,
    params={"picture": Choice(tuple(PICTURES)), "side": Choice(("left", "right", "top", "bottom")),
            "size": FloatRange(lo=0, hi=1, lo_open=True)},
)
