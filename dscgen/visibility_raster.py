"""Evidence from the saved image, with the layout and image-stage draws held fixed."""
import io
import re
from copy import copy, deepcopy
from dataclasses import dataclass, field

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import RendererAgg
from PIL import Image, ImageChops

from .mutator import MutatorRun
from .scene import PlotFailed


def _render(root, handle, hide):
    # The figure is closed after saving, but the original artists survive on their handles.
    buf = io.BytesIO()
    visible = handle.get_visible()
    try:
        if hide:
            handle.set_visible(False)
        with mpl.rc_context(root.spec.rc):
            handle.figure.savefig(buf, dpi=root.spec.dpi, format="png")
    finally:
        handle.set_visible(visible)  # two-color needs the original visible handles
    return buf.getvalue()


def _replay(root, png, *, pixels=False):
    """Repeat the production image stage on copies. Never advance the scene's random streams."""
    from .labels import _plain
    from .pipeline import _stage

    if not any(r.applied and r.mutator.stage == "image" for r in root.runs.values()):
        return png
    panels = [copy(s) for s in root.panels]
    for s in panels:
        s.panels, s.points, s.extra = panels, s.points.copy(), s.extra.copy()
        s.rules = deepcopy(s.rules)  # discard rule writes and range restrictions from the replay
    test = panels[0]
    test.png = png
    test.runs = {k: MutatorRun(r.mutator, r.settings, r.seed) for k, r in root.runs.items()
                 if r.mutator.stage == "image"}
    try:
        _stage(test, "image")
    finally:
        panels.clear()  # release temporary images immediately, even in a many-branch figure
    for key, run in test.runs.items():
        src = root.runs[key]
        if (run.applied != src.applied or _plain(run.values) != _plain(src.values)
                or _plain(run.rng.bit_generator.state) != _plain(src.rng.bit_generator.state)):
            return None
    if test.image.size != root.image.size or not np.array_equal(test.image.xy, root.image.xy):
        return None
    if getattr(test.image, "_source_box", None) != getattr(root.image, "_source_box", None):
        return None
    return (test.image.img, test.output) if pixels else test.output


def _rgb(data):
    with Image.open(io.BytesIO(data)) as im:
        if "A" in im.getbands() and im.getchannel("A").getextrema() != (255, 255):
            # A transparent background needs the viewer's compositing rule.
            return None
        return im.convert("RGB")


def _affine(scene):
    """All image geometry is affine. Use the actual before/after panel corners, including crops."""
    names = scene.points["names"]
    at = [names.index((k,)) for k in ("box_tl", "box_tr", "box_bl")]
    source = scene.points["xy"][at]
    first = scene.points.get("span", (0,))[0]
    dest = scene.image.xy[np.array(at) + first]
    return np.linalg.solve(np.column_stack((source, np.ones(3))), dest)


def _samples(image, y, x):
    """Read RGB at sparse positions without a full-page array in a many-panel figure."""
    left, top = x.min(), y.min()
    tile = image.crop((left, top, x.max() + 1, y.max() + 1))
    return np.asarray(tile)[y - top, x - left, :3]


def _next_cell(point, samples):
    """First pixel entered by the noisy polyline, and the temperature at that crossing."""
    cell = np.floor(point[:2]).astype(int)
    for end in samples:
        if not np.isfinite(end).all():
            return None
        # A tangent touch need not enter another pixel.
        crossed = (end[:2] < cell) | (end[:2] > cell + 1)
        if crossed.any():
            step = end[:2] - point[:2]
            edge = cell + (step > 0)
            part = np.divide(edge - point[:2], step, out=np.full(2, np.inf), where=crossed)
            u = part.min()
            # At a corner both coordinates change together.
            adjacent = cell + (part == u) * np.sign(step).astype(int)
            return adjacent, point[2] + u * (end[2] - point[2])
        point = end
    return None


def _centers(root, line, x, y, index, background):
    """Projected cells reached by the pen at the actual noisy peak or step temperature."""
    radius = line.handle.get_linewidth() * root.spec.dpi / 144
    centers, probes = {}, {}
    xy = line.handle.axes.transData.transform(np.column_stack((line.x, line.y)))
    xy[:, 1] = root.geometry["size"][1] - xy[:, 1]
    samples = np.column_stack((xy, line.T))
    for event in line.drawn_events:
        t = event.truth["tg_C" if event.is_step else "peak_C"]
        if t is None or not line.T[0] <= t <= line.T[-1]:
            continue
        point = np.interp(t, line.T, line.x), np.interp(t, line.T, line.y)
        cx, cy = line.handle.axes.transData.transform(point)
        cy = root.geometry["size"][1] - cy
        # Distance to each source pixel square, not just its centre.
        dx = np.maximum(0, np.abs(x + .5 - cx) - .5)
        dy = np.maximum(0, np.abs(y + .5 - cy) - .5)
        at = dx * dx + dy * dy < radius * radius
        centers[t] = np.unique(index[at])
        if not at.any():
            continue
        # Only the loss test includes neighbours. A thin or steep stroke
        # can fit in one column, or even a single pixel at the centre.
        origin = np.array([cx, cy, t])
        i = np.searchsorted(line.T, t)
        before = _next_cell(origin, samples[:i][::-1])
        after = _next_cell(origin, samples[np.searchsorted(line.T, t, side="right"):])
        if before is None or after is None:
            continue
        across = (x == np.floor(cx)) & (y == np.floor(cy))
        for col, row in (before[0], after[0]):
            across |= (x == col) & (y == row)
        # Each of the three distinct cells must contribute on this branch.
        if across.sum() == 3:
            at |= across
            probes[t] = x[at], y[at], background[at], np.unique(index[at]), (before[1], after[1])
    return centers, probes


def _path(scene, line, matrix, original, hidden):
    """The actual noisy, broken or dashed stroke, clipped by its axes, projected to the final pixel grid."""
    root, handle = scene.panels[0], line.handle
    w, h = root.geometry["size"]
    renderer = RendererAgg(w, h, root.spec.dpi)
    handle.draw(renderer)
    y, x = np.nonzero(np.asarray(renderer.buffer_rgba())[..., 3])
    del renderer
    p = np.column_stack((x + .5, y + .5, np.ones(len(x)))) @ matrix
    W, H = root.image.size
    u, v = np.floor(p).astype(int).T
    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    pixels = v[inside] * W + u[inside]
    if hidden is None or original is None or not len(pixels):
        return np.unique(pixels), None, None, {}

    # Keep the source interval behind each projected pixel. A resampled pixel can
    # straddle a window edge, or combine several distinct source temperatures.
    other = _rgb(hidden)
    if other is None:
        return np.unique(pixels), None, None, {}
    y, x = y[inside], x[inside]
    background = _samples(other, y, x)
    kept = (_samples(original, y, x) != background).any(axis=1)
    box = getattr(root.image, "_source_box", None)
    if box is not None:
        left, top, right, bottom = box
        kept &= (left <= x) & (x < right) & (top <= y) & (y < bottom)
    ax = handle.axes
    lo, hi = ax.get_xlim()
    t = lo - scene.units.x(0.) + (hi - lo) * (x + .5 - ax.bbox.x0) / ax.bbox.width
    path, index = np.unique(pixels, return_inverse=True)
    bounds = np.full((2, len(path)), np.inf)
    bounds[1] = -np.inf
    np.minimum.at(bounds[0], index, t)
    np.maximum.at(bounds[1], index, t)
    bounds[:, index[~kept]] = np.nan
    centers, probes = _centers(root, line, x[kept], y[kept], index[kept], background[kept])
    return path, bounds, centers, probes


def _sampling_scale(root):
    """Independent samples per output pixel. Resolution is the last stage that changes geometry."""
    dpi = root.runs.get("dpi")
    if dpi is None or not dpi.applied or dpi.values["size"][0] != "restored":
        return np.ones(2)
    factor = dpi.values["factor"][0]
    return np.array([max(1, round(n / factor)) / n for n in root.image.size])


def _temperatures(scene, line, indices):
    """Pixel centres in °C, and pixel-wide bins along the panel's own temperature axis."""
    names = scene.points["names"]
    axis = () if line.axes_name == "main" else (line.axes_name,)
    first = scene.points.get("span", (0,))[0]
    tl, tr, bl = [scene.image.xy[first + names.index((k,) + axis)] for k in ("box_tl", "box_tr", "box_bl")]
    y, x = np.divmod(indices, scene.image.size[0])
    # The inverse basis also handles a nonuniform stretch after a rotation.
    u = np.column_stack((x + .5 - tl[0], y + .5 - tl[1])) @ np.linalg.inv([tr - tl, bl - tl])[:, 0]
    lo, hi = line.handle.axes.get_xlim()
    t = lo - scene.units.x(0.) + (hi - lo) * u
    span = np.linalg.norm((tr - tl) * _sampling_scale(scene.panels[0]))
    return t, np.floor(u * span).astype(int), span / abs(hi - lo)


def _missing(root, line, matrix):
    """Temperature intervals lost before stroke rasterization or at the page edges.

    The noisy samples precede the line-breaks cut. Between samples the plotted path and all the
    coordinate maps are linear, so a sign change gives the exact intersection with a frame edge.
    """
    t = line.T
    breaks = (line.parent or line).info.get("line-breaks", {}).get("gaps_C", [[]])[0]
    gaps = [(a, b) for a, b in breaks if a < b]  # an empty open break removes no point
    gaps.extend([(-np.inf, t[0]), (t[-1], np.inf)])

    def clip(edges, *, exclusive=False):
        for distance in edges.T:
            outside = distance <= 0 if exclusive else distance < 0
            if not outside.any():
                continue
            i = np.flatnonzero(outside[:-1] != outside[1:])
            crossings = t[i] + (t[i + 1] - t[i]) * distance[i] / (distance[i] - distance[i + 1])
            cuts = ([t[0]] if outside[0] else []) + list(crossings) + ([t[-1]] if outside[-1] else [])
            for a, b in zip(cuts[::2], cuts[1::2]):
                if a == b and not exclusive:
                    continue
                gaps.append((a, b))
                if exclusive and a < b:
                    # The open gap omits its endpoints. A contact exactly on this edge is also missing.
                    gaps.extend(((a, a), (b, b)))

    ax = line.handle.axes
    xy = ax.transData.transform(np.column_stack((line.x, line.y)))
    lower, upper = ax.bbox.get_points()
    clip(xy - lower)
    clip(upper - xy)
    xy[:, 1] = root.geometry["size"][1] - xy[:, 1]
    box = getattr(root.image, "_source_box", None)
    if box is not None:
        # A later rotation enlarges the page but cannot restore any of the cut stroke.
        clip(xy - box[:2])
        clip(box[2:] - xy, exclusive=True)
    final = xy @ matrix[:2] + matrix[2]
    clip(final)
    clip(root.image.size - final)
    return gaps


def _text_present(artist, root, matrix, image, renderer, original, groups=True):
    """Check that each separated group of strokes survives in the text box. This is not OCR."""
    if not artist.get_visible() or not artist.get_text().strip():
        return False
    corners = artist.get_window_extent(renderer).corners()
    corners[:, 1] = root.geometry["size"][1] - corners[:, 1]
    points = np.column_stack((corners, np.ones(4))) @ matrix
    lower, upper = np.floor(points.min(axis=0)).astype(int), np.ceil(points.max(axis=0)).astype(int)
    if not groups and getattr(root.image, "_source_box", None) is not None:
        # A complete field can survive the loss of another line. Check individual glyphs below.
        lower, upper = np.maximum(lower, 0), np.minimum(upper, image.size)
    if np.any(lower < 0) or np.any(upper > image.size) or np.any(upper <= lower):
        return False
    # A restored character box narrower than one independent sample per character or line
    # cannot establish that the label survived. Ink from interpolation is not such evidence.
    width, height = np.linalg.norm((points[[2, 1]] - points[0]) * _sampling_scale(root), axis=1)
    if artist.get_rotation() % 180 == 90:
        width, height = height, width
    lines = artist.get_text().splitlines()
    columns = [sum(not line[i].isspace() for i in _glyph_indices(artist, line)) for line in lines]
    if width < max(columns) or height < len(lines):
        return False
    if original is image or not groups:
        return any(a != b for a, b in image.crop((*lower, *upper)).getextrema())
    # Sample the final text in its original orientation, even on a turned or stretched page.
    start = np.floor(corners.min(axis=0)).astype(int)
    stop = np.ceil(corners.max(axis=0)).astype(int)
    local = matrix.copy()
    local[2] += start @ matrix[:2]
    area = image.transform(tuple(stop - start), Image.AFFINE, tuple(local.T.ravel()))
    across = 1 if artist.get_rotation() % 180 == 90 else 0

    def occupied(crop):
        return np.any(np.ptp(np.asarray(crop), axis=across) != 0, axis=1)

    expected = occupied(original.crop((*start, *stop)))
    seen = occupied(area)
    edges = np.flatnonzero(np.diff(np.r_[False, expected, False])).reshape(-1, 2)
    return bool(len(edges)) and all(seen[a:b].any() for a, b in edges)


def _speck_mask(root):
    """Replay only the opaque specks on transparency, once at the final page size."""
    run = root.runs.get("specks")
    if run is None or not run.applied:
        return None
    if not hasattr(root, "_visibility_specks"):
        probe = copy(root)
        probe.image = copy(root.image)
        probe.image.transform(lambda im: Image.new("RGBA", im.size), None)
        run.mutator.apply(probe, MutatorRun(run.mutator, run.settings, run.seed))
        root._visibility_specks = probe.image.img.getchannel("A").convert("1")
    return root._visibility_specks


def _glyph_indices(artist, line):
    """String positions printed by Agg. MathText commands have no ink of their own."""
    if "$" in line and artist._preprocess_math(line)[1]:
        # Braces outside a complete MathText command are part of the printed name.
        tokens = re.finditer(r"\$\\math(?:it|bfit|default)\{([^{}$]*)\}\$|([^$])", line)
        return [i for token in tokens for i in range(*token.span(token.lastindex))]
    return range(len(line))


@dataclass
class _GlyphScan:
    """Resolve a disputed sample by changing only this character in the unscaled PNG."""
    root: object
    original: Image.Image
    origin: tuple
    background: object
    foreground: np.ndarray
    cells: np.ndarray

    def compare(self, pixels, draw, indices, glyphs):
        x, y = self.origin
        h, w = self.foreground.shape
        box = (x, y, x + w, y + h)
        raw = np.asarray(self.original.crop(box))
        base = self.background
        if isinstance(base, bytes):
            base = np.asarray(_rgb(base).crop(box))

        def paint(row):
            pixels[..., :3] = base
            pixels[..., 3] = 255
            draw(row)

        paint(glyphs)
        matches = np.all(pixels[..., :3] == raw, axis=2)
        for i, mask in indices.items():
            if not matches[mask].all():
                continue  # another layer covered the text; retain the measured edges
            paint(glyphs[:i] + glyphs[i + 1:])
            tile = raw.copy()
            tile[mask] = pixels[mask][:, :3]
            yield i, self.changed(tile)

    def changed(self, tile):
        return bool(_patch_changed(self.root, self.original, self.origin, tile))


def _patch_changed(root, original, origin, tile):
    """Replay a local removal. A failed replay proves neither presence nor absence."""
    page = original.convert("RGBA")
    page.paste(Image.fromarray(tile), origin)
    buf = io.BytesIO()
    page.save(buf, format="PNG", compress_level=0)
    replay = _replay(root, buf.getvalue(), pixels=True)
    if replay is None:
        return None
    before, encoded = replay
    if encoded == root.output:
        return False
    # Specks are identical in both scans. JPEG spread alone cannot create a hit.
    delta = ImageChops.difference(root.image.img.convert("RGB"), before.convert("RGB"))
    box = delta.getbbox()
    if box is None or root.image.format != "jpeg":
        return box is not None
    decoded = ImageChops.difference(_rgb(root.output).crop(box), _rgb(encoded).crop(box))
    return bool(np.any(np.asarray(delta.crop(box)).any(axis=2) & np.asarray(decoded).any(axis=2)))


class _GlyphRenderer(RendererAgg):
    """Keep the original glyph positions, including kerning, when testing one letter at a time."""
    def __init__(self, width, height, dpi, seen, minus, outside, scan=None):
        super().__init__(width, height, dpi)
        self.samples = np.nonzero(seen) + (3,)
        self.minus = None if minus is None else np.nonzero(minus) + (3,)
        self.outside = None if outside is None else np.nonzero(outside) + (3,)
        self.rows = []
        self.scan = scan

    def _draw_text_glyphs_and_boxes(self, gc, x, y, angle, glyphs, boxes):
        row = []
        if self.scan is not None:
            glyphs = list(glyphs)
            counts = np.zeros(self.scan.cells.size, int)
            probes = {}
        for i, glyph in enumerate(glyphs):
            super()._draw_text_glyphs_and_boxes(gc, x, y, angle, [glyph], ())
            samples = self.samples
            if self.minus is not None and any(glyph[2] == glyph[0].get_char_index(ord(c)) for c in "−-"):
                samples = self.minus
            pixels = np.asarray(self.buffer_rgba())
            intact = self.outside is None or not pixels[self.outside].any()
            hit = intact and pixels[samples].any()
            if self.scan is not None:
                mask = np.nonzero(pixels[..., 3])
                counts[np.unique(self.scan.cells[mask])] += 1
                if mask[0].size and intact and (hit or samples is self.minus):
                    probes[i] = mask
            row.append((glyph[0], glyph[2], hit))
            self.clear()
        if self.scan is not None:
            # A pixel shared with another glyph cannot establish which one survived the scan.
            unshared = (counts[self.scan.cells] == 1) & self.scan.foreground
            pending = {i: m for i, m in probes.items() if not row[i][2] or not unshared[m].any()}
            if pending:
                draw = super()._draw_text_glyphs_and_boxes

                def paint(gs):
                    draw(gc, x, y, angle, gs, boxes)

                for i, hit in self.scan.compare(pixels, paint, pending, glyphs):
                    row[i] = (*row[i][:2], hit)
                self.clear()
        self.rows.append(row)


def _lost_letters(artist, bounds, seen, minus=None, outside=None, scan=None):
    """A neighbouring digit can overhang the advance. Require pixels of each glyph itself."""
    from matplotlib.text import Text
    from matplotlib.transforms import Affine2D
    from .readability import _local

    x, y, w, h = bounds
    renderer = _GlyphRenderer(w, h, artist.figure.dpi, seen, minus, outside, scan)
    Text.draw(_local(artist, Affine2D().translate(-x, -y)), renderer)
    text = artist.get_text()
    lines = text.split("\n")
    if len(renderer.rows) != len(lines):
        return tuple(i for i, char in enumerate(text) if not char.isspace())
    lost, first = [], 0
    for line, glyphs in zip(lines, renderer.rows):
        indices = _glyph_indices(artist, line)
        found = set()
        for i, (font, code, hit) in zip(reversed(indices), reversed(glyphs)):
            # A ligature in the substance can merge several characters. Match the exact suffix.
            if len(indices) != len(glyphs) and font.get_char_index(ord(line[i])) != code:
                break
            if code and hit:
                found.add(i)
        lost.extend(first + i for i in indices if not line[i].isspace() and i not in found)
        first += len(line) + 1
    return tuple(lost)


def _letter_difference(root, artist, image, *, source=False):
    """Hide the lettering only; leave an annotation's backing in place."""
    alpha = artist.get_alpha()
    try:
        artist.set_alpha(0)
        blank = _render(root, artist, hide=False)
    finally:
        artist.set_alpha(alpha)
    binary = root.runs.get("two-color")
    scan = source and binary and binary.applied
    replay = _replay(root, blank, pixels=True) if scan else _replay(root, blank)
    before = None
    if scan and replay is not None:
        before, replay = replay
    other = _rgb(replay) if replay is not None else None
    if other is None or other.size != image.size:
        return (None, None) if source else None
    diff = ImageChops.difference(image, other)
    return (diff, (blank, before)) if source else diff


def _missing_glyphs(artist, root, matrix, image, renderer, original, *, difference=False, tick=False, blank=None):
    """Character positions without a surviving stroke. Check each printed line separately."""
    from .readability import _Mark

    mark = _Mark(0, "", artist, artist.get_window_extent(renderer))
    x, y, w, h = mark.bounds
    top = root.geometry["size"][1] - y - h
    turn = round(artist.get_rotation() / 90) % 4
    ink = np.rot90(mark.masks[0][::-1], -turn)
    raw = np.rot90(np.asarray(original.crop((x, top, x + w, top + h))), -turn)
    # The page can be cut before a rotation expands its canvas. Count clipping in the PNG.
    outside = None
    box = getattr(root.image, "_source_box", None)
    if box is not None:
        left, upper, right, lower = box
        if x < left or top < upper or x + w > right or top + h > lower:
            yy, xx = np.ogrid[top:top + h, x:x + w]
            outside = np.rot90((xx < left) | (xx >= right) | (yy < upper) | (yy >= lower), -turn)
    if not difference and ink.any():
        bg = np.rint(255 * np.array(artist.figure.get_facecolor()[:3])).astype(np.uint8)
        painted = np.any(raw != bg, axis=2)
        if image is original and outside is None and np.array_equal(ink != 0, painted):
            return ()
        if artist is getattr(artist.axes, "title", None) and (painted & (ink == 0)).any():
            # A foreign stroke through the title needs one causal comparison, shared by its fields.
            image, blank = _letter_difference(root, artist, image, source=True)
            if image is None:
                return tuple(range(len(artist.get_text())))
            difference = True

    # Only an unresampled page preserves the side and sign of an individual pixel step.
    aligned = not any(r.applied and r.mutator.image_step in ("geometry", "resolution") for r in root.runs.values())

    def edges(rgb, covered=None, *, strict=aligned, vertical=False):
        # A horizontal rule can give every column contrast but has no edges across a glyph.
        p, q = (np.s_[:-1, :], np.s_[1:, :]) if vertical else (np.s_[:, :-1], np.s_[:, 1:])
        a, b = ink[p], ink[q]
        left, right = rgb[p], rgb[q]
        if strict:
            x0, x1 = raw[p], raw[q]
            step = (((x0 > x1) & (left > right)) | ((x0 < x1) & (left < right))).any(axis=2)
        else:
            step = (a != b) & (left != right).any(axis=2)
        if covered is not None:
            step &= ~(covered[p] | covered[q])
        if outside is not None:
            step &= ~(outside[p] | outside[q])
        hit = np.zeros(ink.shape, bool)
        hit[p] = step & (a > b) if strict else step
        hit[q] |= step & (a < b) if strict else step
        return hit & (ink != 0)

    minus = scan = None
    if image is original:
        seen = edges(raw)
    else:
        local = matrix.copy()
        local[2] += np.array([x, top]) @ matrix[:2]

        def tile(source):
            crop = source.transform((w, h), Image.AFFINE, tuple(local.T.ravel()))
            return np.rot90(np.asarray(crop), -turn)

        area = tile(image)
        seen = (ink != 0) & area.any(axis=2) if difference else edges(raw) & edges(area)
        # JPEG spreads neighbouring strokes. A speck or its edge is not a glyph.
        specks = _speck_mask(root)
        pre = None
        if root.image.format == "jpeg" or specks is not None:
            covered = None if specks is None else tile(specks)
            pre = tile(root.image.img)[..., :3]
            seen &= edges(pre, covered)

        if tick and not aligned and any(c in artist.get_text() for c in "−-"):
            # A reduced minus can lose both ends. Check the sides of the bar as well,
            # requiring the same direction of contrast to exclude the adjacent digit.
            minus = np.zeros(ink.shape, bool)
            for vertical in (False, True):
                hit = edges(area, strict=True, vertical=vertical)
                if pre is not None:
                    hit &= edges(pre, covered, strict=True, vertical=vertical)
                minus |= hit
            minus = np.rot90(minus, turn)

        binary = root.runs.get("two-color")
        if binary and binary.applied:
            from .mutators.two_color import brightness

            if pre is None:
                pre = tile(root.image.img)[..., :3]
            if blank is not None:
                background, before = blank
                foreground = (tile(before)[..., :3] != pre).any(axis=2)
            else:
                base = artist.figure.get_facecolor()
                white = brightness(base) > binary.values["threshold"][0]
                foreground = pre[..., 0] != (255 if white else 0)
                background = np.rint(255 * np.array(base[:3]))
            if specks is not None:
                foreground &= ~covered
            # Neighbours can occupy the same reduced sample without sharing a PNG pixel.
            yy, xx = np.ogrid[:h, :w]
            sample = local * _sampling_scale(root)
            u, v = (np.floor((xx + .5) * a + (yy + .5) * b + c) for a, b, c in sample.T)
            _, cells = np.unique(v * root.image.size[0] + u, return_inverse=True)
            scan = _GlyphScan(root, original, (x, top), background, np.rot90(foreground & seen, turn),
                              cells.reshape(h, w))

    clipped = None if outside is None else np.rot90(outside, turn)
    return _lost_letters(artist, mark.bounds, np.rot90(seen, turn), minus, clipped, scan)


def _scale(axis, unit, present, label, missing=lambda a: (), *, unit_only=None):
    """Two distinct visible ticks are needed to infer an affine scale and its offset."""
    if not axis.axes.axison or not axis.axes.get_visible() or not axis.get_visible():
        return "missing_tick_labels"
    lo, hi = sorted(axis.get_view_interval())
    # majorTicks can also hold unused labels from earlier, denser layouts.
    ticks = {a: k.get_loc() for k in axis.get_major_ticks() if k.get_visible() and lo <= k.get_loc() <= hi
             for a in (k.label1, k.label2) if a.get_visible() and a.get_text()}
    values = {}
    for a, position in ticks.items():
        if position in values or not present(a):
            continue
        number = a.get_text().removesuffix(" " + unit)
        printed = "".join(number[i] for i in _glyph_indices(a, number))
        try:
            value = float(printed.replace("−", "-").replace(",", "."))
        except ValueError:
            continue
        if np.isfinite(value) and value not in values.values() and not any(i < len(number) for i in missing(a)):
            values[position] = value
            if len(values) == 2:
                break
    if len(values) < 2:
        return "missing_tick_labels"
    offset = axis.offsetText
    if offset.get_text() and (not present(offset) or missing(offset)):
        return "missing_offset"
    for a in (*ticks, label):
        text = a.get_text()
        start = text.casefold().find(unit.casefold())
        if start < 0:
            continue
        # A lost axis name or a lost digit beside item 40's unit need not erase the unit.
        if not present(a) and not (unit_only and unit_only(a) and missing(a)):
            continue
        if not any(start <= i < start + len(unit) for i in missing(a)):
            return ""
    return "missing_unit"


def _cropped_box(artist, root, renderer):
    """A page edge can cut through a text's advance without cutting any of its ink."""
    crop = getattr(root.image, "_source_box", None)
    if not crop or not artist.get_visible() or not artist.get_text():
        return False
    left, top, right, bottom = crop
    x0, y0, x1, y1 = artist.get_window_extent(renderer).extents
    height = root.geometry["size"][1]
    return x0 < left or height - y1 < top or x1 > right or height - y0 > bottom


def _calibration(scene, line, matrix, image, original=None):
    root, ax = scene.panels[0], line.handle.axes
    renderer = RendererAgg(1, 1, root.spec.dpi)
    if original is None:
        original = image if root.png == root.output else _rgb(root.png)
    if original is None:
        return "uncertain_digits", "uncertain_digits", "", ()
    checked = {}

    def present(artist):
        if artist not in checked:
            checked[artist] = _text_present(artist, root, matrix, image, renderer, original)
            if not checked[artist] and _cropped_box(artist, root, renderer):
                checked[artist] = (_text_present(artist, root, matrix, image, renderer, original, False)
                                   and not missing(artist))
        return checked[artist]

    if not hasattr(scene, "_visibility_glyphs"):
        scene._visibility_glyphs = {}

    def missing(artist):
        if artist not in scene._visibility_glyphs:
            tick = artist not in (main.title, main.xaxis.label, ylabel)
            scene._visibility_glyphs[artist] = _missing_glyphs(artist, root, matrix, image, renderer, original, tick=tick)
        return scene._visibility_glyphs[artist]

    # Strips and right scales use their own y ticks but share the main temperature axis and title.
    main = next((a for a in ax.get_shared_x_axes().get_siblings(ax)
                 if a.xaxis.get_visible() and a in ax.figure.axes), ax)
    ylabel = main.yaxis.label if line.axes_name.startswith("strip ") else ax.yaxis.label
    right = scene.runs.get("right-scale")
    right_strips = right.values.get("strip_axes", [[]])[0] if right else []
    if line.axes_name in right_strips:
        # All right strips share the label of the first curve selected by item 35.
        ylabel = scene.curves[right.values["curves"][0][0]].handle.axes.yaxis.label
    end = scene.runs.get("unit-at-end")

    def unit_only(artist):
        if artist is not main.xaxis.label and artist is not ylabel:
            if not (end and end.applied and artist.get_text().endswith(" " + scene.units.x_unit)):
                return False
        return _text_present(artist, root, matrix, image, renderer, original, False)

    x = _scale(main.xaxis, scene.units.x_unit, present, main.xaxis.label, missing, unit_only=unit_only)
    y = _scale(ax.yaxis, scene.units.y_unit, present, ylabel, missing, unit_only=unit_only)
    title = main.title
    # A missing name or optional mass must not suppress a separately printed rate.
    shown = (title.get_text() if title.get_alpha() != 0 and
             _text_present(title, root, matrix, image, renderer, original, False) else "")
    if x or y or not any(c.isdigit() for c in shown):
        return x, y, shown, ()
    lost = missing(title)
    italic = scene.runs.get("italic")
    if "$" in shown and italic and italic.applied and "symbols" in italic.values["groups"][0]:
        from .mutators.italic import is_bold, symbolize

        # Item 113 changes the title's markup. Accept only its exact transformation.
        source = scene.title_text
        if source and "$" not in source and shown == symbolize(source, is_bold(scene, "title", title), False):
            indices = _glyph_indices(title, shown.replace("\n", " "))
            if "".join(shown[i] for i in indices) == source:
                shown = source
                lost = tuple(i for i, j in enumerate(indices) if j in lost)
    return x, y, shown, lost


def _printed(scene, artist):
    """Require the letters themselves to contribute after scanning, even over a line or a backing."""
    root, fig = scene.panels[0], artist.figure
    if fig is None or artist.axes is None or not artist.axes.get_visible() or artist not in artist.axes.texts:
        return False
    image = _rgb(root.output)
    original = image if root.png == root.output else _rgb(root.png)
    if image is None or original is None:
        return False
    # The registered form and owner were checked before the raster comparison.
    # Losing an optional "Sample mass:" need not hide the number and mg.
    first = 0
    if artist is getattr(scene.texts, "mass_label", None):
        first = scene.runs["mass-text"].values["form"][0].index("{m}")
    matrix = _affine(scene)
    renderer = RendererAgg(1, 1, root.spec.dpi)

    def present(sample):
        if _text_present(artist, root, matrix, sample, renderer, original, first == 0):
            return True
        # A partial box still needs all required glyphs inside the source page below.
        return (first == 0 and _cropped_box(artist, root, renderer)
                and _text_present(artist, root, matrix, sample, renderer, original, False))

    dpi = fig.dpi
    try:
        with mpl.rc_context(root.spec.rc):
            fig.set_dpi(root.spec.dpi)
            if not present(image):
                return False
            diff, blank = _letter_difference(root, artist, image, source=True)
            if diff is None or not present(diff):
                return False
            lost = _missing_glyphs(artist, root, matrix, diff, renderer, original, difference=True, blank=blank)
            return not any(i >= first for i in lost)
    finally:
        fig.set_dpi(dpi)


def printed(scene, artist):
    """One comparison per additional calibration label, shared across events and branches."""
    if not hasattr(scene, "_visibility_printed"):
        scene._visibility_printed = {}
    if artist not in scene._visibility_printed:
        try:
            scene._visibility_printed[artist] = _printed(scene, artist)
        except (PlotFailed, np.linalg.LinAlgError):
            scene._visibility_printed[artist] = False
    return scene._visibility_printed[artist]


@dataclass
class Stroke:
    t: np.ndarray                # temperature for each projected stroke pixel
    columns: np.ndarray          # pixel-wide bins along the temperature axis
    hit: np.ndarray              # decoded output changed at that stroke pixel
    changed_t: np.ndarray        # all differences, including resampling/JPEG spread
    calibration: tuple
    pixels_per_C: float
    missing: list                # intervals omitted from the stroke, not part of the expected pixel set
    path: np.ndarray | None = None      # flattened final pixel indices, aligned with t
    source_t: np.ndarray | None = None  # retained source temperature bounds per pixel
    centers: dict | None = None         # noisy centre temperature -> positions in path
    probes: dict | None = None          # source pixels, background, projections and arc limits
    center_checks: dict = field(default_factory=dict)


def center_erased(scene, data, t):
    """Test a formerly drawn centre only after all usual stroke checks passed."""
    if not data.probes or t not in data.probes:
        return False
    if t in data.center_checks:
        return data.center_checks[t]
    x, y, background, at, (low, high) = data.probes[t]
    if len(at) < 2 or any(a <= high and b >= low for a, b in data.missing):
        return False
    if (data.hit[at] & np.isfinite(data.source_t[0, at])).any():
        return False
    # Removing only these cells also tests resampled ink displaced from their projections.
    root = scene.panels[0]
    original = _rgb(root.png)
    left, top = x.min(), y.min()
    tile = np.array(original.crop((left, top, x.max() + 1, y.max() + 1)))
    tile[y - top, x - left] = background
    try:
        changed = _patch_changed(root, original, (left, top), tile)
    except (PlotFailed, np.linalg.LinAlgError):
        changed = None
    data.center_checks[t] = None if changed is None else not changed
    return data.center_checks[t]


def _measure(scene, line):
    root, handle = scene.panels[0], line.handle
    if handle is None or not handle.get_visible():
        return None
    if not hasattr(root, "_visibility_repeated"):
        png = _render(root, handle, hide=False)
        root._visibility_repeated = png == root.png and _replay(root, png) == root.output
    if not root._visibility_repeated:
        return None
    blank = _render(root, handle, hide=True)
    effects = ("geometry", "resolution", "black-and-white", "specks", "jpeg")
    processed = any(r.applied and r.mutator.image_step in effects for r in root.runs.values())
    jpeg = root.image.format == "jpeg"
    hidden = _replay(root, blank, pixels=True) if jpeg else _replay(root, blank)
    if hidden is None:
        return None
    if jpeg:
        before, hidden = hidden
    actual, other = _rgb(root.output), _rgb(hidden)
    if actual is None or other is None or actual.size != other.size:
        return None
    diff = ImageChops.difference(actual, other)
    changed = np.flatnonzero(np.asarray(diff.convert("L", (1, 1, 1, 0))))
    del diff, other
    matrix = _affine(scene)
    fig, dpi = handle.figure, handle.figure.dpi
    try:
        with mpl.rc_context(root.spec.rc):
            # Label positions mix axes fractions and display pixels from the last save.
            fig.set_dpi(root.spec.dpi)
            original = actual if root.png == root.output else _rgb(root.png)
            path, source_t, centers, probes = _path(scene, line, matrix, original, blank if processed else None)
            if jpeg and source_t is not None:
                # Require the same pixel to change before compression. Specks cancel.
                y, x = np.divmod(path, root.image.size[0])
                unchanged = (_samples(root.image.img, y, x) == _samples(before, y, x)).all(axis=1)
                source_t[:, unchanged] = np.nan
            missing = _missing(root, line, matrix)
            calibration = _calibration(scene, line, matrix, actual, original)
    finally:
        fig.set_dpi(dpi)
    t, columns, pixels_per_C = _temperatures(scene, line, path)
    changed_t, _, _ = _temperatures(scene, line, changed)
    return Stroke(t, columns, np.isin(path, changed), changed_t, calibration, pixels_per_C, missing,
                  path if source_t is not None else None, source_t, centers, probes)


def stroke(scene, line):
    """One comparison per branch, independent of event count. Only sparse evidence is kept."""
    if not hasattr(line, "_visibility_stroke"):
        try:
            line._visibility_stroke = _measure(scene, line)
        except (PlotFailed, np.linalg.LinAlgError):
            line._visibility_stroke = None
    return line._visibility_stroke


def uniform(root):
    if not hasattr(root, "_visibility_uniform"):
        image = _rgb(root.output)
        root._visibility_uniform = image is not None and all(a == b for a, b in image.getextrema())
    return root._visibility_uniform
