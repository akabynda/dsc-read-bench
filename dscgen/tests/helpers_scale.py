"""Printed-scale probes and test placement rules shared by mutator tests."""
import contextlib

import numpy as np

from dscgen import MUTATORS
from dscgen.draw import fraction_to_pixels
from dscgen.mutator import Mutator


def _keep_y_numbers(scene, m):
    """At draw_final: each printed number of the vertical axis inside the frame, with the pixel row of its middle in
    the saved image."""
    def keep(scene, fig, axes):
        ax, dpi = axes["main"], scene.spec.dpi
        size = tuple(int(v + 1e-8) for v in fig.get_size_inches() * dpi)
        renderer = fig.canvas.get_renderer()
        low, high = sorted(ax.get_ylim())
        out = []
        for t in ax.get_yticklabels():
            if t.get_text() and t.get_visible() and low <= t.get_position()[1] <= high:
                box = t.get_window_extent(renderer)
                frac = fig.transFigure.inverted().transform([[(box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2]])
                out.append((t.get_text(), float(fraction_to_pixels(frac, fig, dpi, size)[0, 1])))
        scene.info["y_numbers"] = out
    scene.on("draw_final", keep)


def _spread(scene, m):
    """A stand-in for a placement rule such as item 88's: with several curves, curve i is moved up by i times 1.5 of the
    widest drawn range, in plot units, by wrapping its y_map."""
    def place(scene):
        step = 1.5 * max(np.nanmax(y) - np.nanmin(y) for y in (c.y_map(c.noisy) for c in scene.curves))
        for i, c in enumerate(scene.curves):
            c.y_map = (lambda old, k: lambda v: old(v) + k)(c.y_map, i * step)
        return "spread"
    scene.rules.place_vertically = place


PROBE = Mutator(9201, "test-y-numbers", "draw", {}, _keep_y_numbers)
SPREAD = Mutator(9202, "test-spread", "layout", {}, _spread, order=88)  # where item 88 sets its rule


@contextlib.contextmanager
def with_on(cfg, *mutators):
    """cfg with these test mutators registered and on. While they are registered load() fails, as they have no
    protocol file: load configs before."""
    for m in mutators:
        MUTATORS[m.key] = m
    try:
        yield cfg.update({"mutators": {m.key: {"on": True, "p": 1} for m in mutators}})
    finally:
        for m in mutators:
            MUTATORS.pop(m.key, None)


def probed(cfg):
    """cfg with a probe on that keeps the printed vertical numbers and their pixel rows (printed_scale reads them)."""
    return with_on(cfg, PROBE)


def printed_scale(s):
    """The vertical numbers as printed, read at their pixel rows: (value at a pixel row, change per pixel down), from
    a straight line through the printed numbers. A number's box is centred about 2.5 px below its tick (the box holds
    the font's descent), so values read at a row are good to a few pixels."""
    values = [float(text.replace("\N{MINUS SIGN}", "-")) for text, _ in s.info["y_numbers"]]
    rows_px = [y for _, y in s.info["y_numbers"]]
    assert len(values) >= 3
    slope, intercept = np.polyfit(rows_px, values, 1)
    return (lambda y: slope * y + intercept), slope
