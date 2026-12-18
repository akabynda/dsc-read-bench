"""Opaque plot backgrounds above event coordinates, in the saved figure's draw order."""
from contextlib import ExitStack
from copy import copy

import numpy as np
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.patches import Patch, Rectangle

from .boundaries import POINTS, ROLES


def _backgrounds(fig):
    """Axes, legend faces and deliberately registered solid obstacles, including nested insets."""
    for legend in fig.legends:
        yield legend.get_frame()
    axes = list(fig.axes)
    while axes:
        ax = axes.pop()
        axes.extend(ax.child_axes)
        yield ax.patch
        if (legend := ax.get_legend()) is not None:
            yield legend.get_frame()
        for patch in ax.patches:
            # zoom-fragment switches its axes off and supplies its own full-axes background.
            if (patch.get_gid() == "dscgen-opaque-block"
                    or isinstance(patch, Rectangle) and patch.get_data_transform() == ax.transAxes
                    and patch.get_bbox().bounds == (0, 0, 1, 1)):
                yield patch
    for patch in fig.patches:
        if patch.get_gid() == "dscgen-opaque-block":
            yield patch


def _replace_draw(stack, artist, draw):
    if "draw" in vars(artist):
        stack.callback(setattr, artist, "draw", artist.draw)
    else:
        stack.callback(delattr, artist, "draw")
    artist.draw = draw


def foreground(scenes, fig, size):
    """Sample each solid background in isolation on a second Agg canvas at export DPI.

    Only already drawn curves can be hidden. Distinct curves sharing a pixel can
    therefore lie on opposite sides of the same background in the draw order.
    """
    w, h = size
    owners, probes = {}, []
    for scene in scenes:
        points = scene.points
        points["occluded"] = {}
        curves = [*scene.curves, *getattr(scene, "appearances", ())]
        lines = {(line.index, line.branch): line for c in curves for line in c.lines}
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
            opaque[indices] = False
            seen[indices] = True
        return draw_line

    def measure(patch):
        def draw_face(renderer):
            if not seen.any() or not patch.get_visible() or patch.get_facecolor()[3] != 1:
                return
            # Legend geometry is final only now. Keep the actual path and clip, omitting its border.
            face = copy(patch)
            face.set_linewidth(0)
            face.set_hatch(None)
            face.set_path_effects([])
            alpha[rows, cols] = 0
            Patch.draw(face, renderer)
            opaque[:] |= seen & (alpha[rows, cols] == 255)
        return draw_face

    with ExitStack() as stack:
        for handle, indices in owners.items():
            _replace_draw(stack, handle, observe(handle.draw, indices))
        for patch in _backgrounds(fig):
            _replace_draw(stack, patch, measure(patch))
        fig.draw(renderer)
    for i, (out, key, _, _) in enumerate(probes):
        if seen[i]:
            out[key] = bool(opaque[i])
