"""Foreground opacity at event coordinates, in the actual order of the saved figure."""
from contextlib import ExitStack

import numpy as np
from matplotlib.backends.backend_agg import RendererAgg

from .boundaries import POINTS, ROLES


def foreground(scenes, fig, size):
    """Measure later paint on a separate Agg canvas at export DPI, including clipped artists.

    At each recorded line, read the opacity above earlier lines and clear only our
    probe pixels. The line's own points start measuring after its stroke. Keep
    separate results even for two lines with points on the same pixel.
    """
    w, h = size
    owners, probes = {}, []
    for scene in scenes:
        points = scene.points
        points["occluded"] = {}
        lines = {(line.index, line.branch): line for c in scene.curves for line in c.lines}
        for key, (x, y) in zip(points["names"], points["xy"], strict=True):
            if key[0] not in POINTS + ROLES or not (0 <= x < w and 0 <= y < h):
                continue
            line = lines[key[1], key[3] if len(key) == 4 else 0]
            handle = line.handle
            if key[0] == "peak":
                marker = getattr(line.drawn_events[key[2]], "top_marker", None)
                if marker is not None and marker.get_visible():
                    handle = marker
            if handle is None or not handle.get_visible() or not handle.axes.get_visible():
                continue
            owners.setdefault(handle, []).append(len(probes))
            probes.append((points["occluded"], key, int(x), int(y)))
    if not probes:
        return
    renderer = RendererAgg(*fig.bbox.size, fig.dpi)
    alpha = np.asarray(renderer.buffer_rgba())[:, :, 3]
    if alpha.shape != (h, w):
        raise ValueError("Visibility canvas differs from exported PNG")
    _, _, cols, rows = zip(*probes)
    cols, rows = np.array(cols), np.array(rows)
    opaque = np.zeros(len(probes), dtype=bool)
    seen = np.zeros_like(opaque)

    def observe(draw, indices):
        def draw_line(renderer):
            draw(renderer)
            opaque[:] |= alpha[rows, cols] == 255
            opaque[indices] = False
            seen[indices] = True
            alpha[rows, cols] = 0
        return draw_line

    with ExitStack() as stack:
        for handle, indices in owners.items():
            if "draw" in vars(handle):
                stack.callback(setattr, handle, "draw", handle.draw)
            else:
                stack.callback(delattr, handle, "draw")
            handle.draw = observe(handle.draw, indices)
        fig.draw(renderer)
    opaque |= alpha[rows, cols] == 255
    for i, (out, key, _, _) in enumerate(probes):
        if seen[i]:
            out[key] = bool(opaque[i])
