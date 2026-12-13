"""Item 62, strips: the frame is cut into strips of equal height one under another, one curve in each, each strip an
axes of its own registered as "strip 0" (the bottom one), "strip 1", ..., so a curve's label rows carry its strip's
name, limits and box. The order of the strips is random (a level drawn for each curve). Their scales are pieces of one
scale, its numbers continuing from strip to strip, or each strip has its own.

One scale: the vertical placement of the curves is replaced by stacking them in plot units, through their y_map, in
the order of their levels: each curve's middle (between its lowest and highest point, all its lines) is a strip's
height S above the one below, where S is the largest range of a curve plus matplotlib's margin of 5 % on each side; the
bottom curve stays where it was drawn. The strips' limits then cut that scale into pieces of S: a curve's strip is its
place in the stack. Item 32's offset and item 33's sign change, which wrap the placement, act after the stacking; an
inverted axis puts the lowest numbers on top. Own scales: the curves keep their own numbers (including any item 61 shift)
and each strip's limits come from its own curve, from its lowest to its highest point with matplotlib's margins or
the configured y margins. One scale keeps its fixed margins; both modes record explicit combined-axis limits as
overridden because they do not describe the separate strips. The actual limits are recorded for every strip.

The strips are made inside the main axes, which keeps the frame, the temperature axis at the bottom, the title, the
legend and the one label of the vertical axis for the whole height, placed left of every strip's numbers (the strips
join its label's alignment group). The main axes' own vertical axis counts strips (0 at the bottom edge, 1 at the
first boundary, ...) and shows no ticks or numbers. Curves selected by item 35 keep its right-hand scale and
relative height within their individual strips. With one curve there are no strips."""
import numpy as np
from matplotlib.ticker import FixedLocator, Locator, NullLocator

from ..axes import align_strip_labels, fixed_axes, label_groups, line_range
from ..mutator import Mutator
from ..params import Choice

SCALES = ("one scale", "own scales")
MARGIN = 0.05  # matplotlib's margin on each side of the data: a curve's room in its piece of the one scale
NUMBER_HEIGHT = 1.2  # a tick number's box in font sizes: 1.0 measured (DejaVu Sans, matplotlib 3.11), with room


def strip_name(band):
    return f"strip {band}"


class InsideStrip(Locator):
    """Another locator's ticks whose numbers fit in the strip without touching: ticks at least half a number's height
    and 1 pt from the strip's edges, as numbers are centered on their ticks, so numbers of neighbouring strips do not
    meet at a boundary; where the step is shorter than a number's height and 2 pt, every k-th tick, the multiples of
    k steps. A strip none of whose ticks fits keeps the one the locator gives nearest its middle in the part that fits,
    if there is one."""

    def __init__(self, inner):
        self.inner = inner

    def set_axis(self, axis):
        super().set_axis(axis)
        self.inner.set_axis(axis)

    def tick_values(self, vmin, vmax):
        return self.inner.tick_values(vmin, vmax)

    def __call__(self):
        locs = np.asarray(self.inner(), float)
        low, high = sorted(self.axis.get_view_interval())
        height = self.axis.axes.get_window_extent().height  # pixels
        if not height > 0 or not high > low:
            return locs
        size = self.axis.majorTicks[0].label1.get_fontsize() * self.axis.get_figure(root=True).dpi / 72  # pixels
        per_px = (high - low) / height
        a, b = low + (NUMBER_HEIGHT * size / 2 + 1) * per_px, high - (NUMBER_HEIGHT * size / 2 + 1) * per_px
        if not b > a:
            return np.array([])
        kept = locs[(locs >= a) & (locs <= b)]
        if kept.size == 0:
            near = np.asarray(self.inner.tick_values(a, b), float)
            near = near[(near >= a) & (near <= b)]
            return near[[np.argmin(np.abs(near - (a + b) / 2))]] if near.size else near
        if kept.size > 1:
            step = float(np.min(np.diff(kept)))
            k = int(np.ceil((NUMBER_HEIGHT * size + 2) * per_px / step))
            if k > 1:
                multiple = np.isclose(np.round(kept / step) % k, 0)
                kept = kept[multiple] if multiple.any() else kept[::k]
        return kept


def moved(y_map, offset):
    return lambda v: y_map(v) + offset


def stack(scene, levels, m):
    """The placement rule of one scale: each curve moved through its y_map so that its middle stands S above the
    middle of the curve one level lower; the curve at level 0 stays."""
    ranges = [line_range(c, lambda line, c=c: (line.y_map or c.y_map)(line.noisy)) for c in scene.curves]
    S = max(hi - lo for lo, hi in ranges) * (1 + 2 * MARGIN)
    lo0, hi0 = ranges[levels.index(0)]
    first = (lo0 + hi0) / 2
    for c, (lo, hi), level in zip(scene.curves, ranges, levels):
        offset = first + level * S - (lo + hi) / 2
        m.record("offset", offset, into=c)
        if offset:
            c.y_map = moved(c.y_map, offset)


def one_scale_pieces(ranges, inverted):
    """For one scale: (band of each curve, limits of each band, value at its bottom edge first). The middles are
    equally spaced by the stacking; the pieces, of that spacing, start half a spacing below the lowest middle. The
    lowest piece is the bottom band, or the top one when values grow downward."""
    middles = np.array([(lo + hi) / 2 for lo, hi in ranges])
    n = len(ranges)
    S = (middles.max() - middles.min()) / (n - 1)
    rank = np.empty(n, int)
    rank[np.argsort(middles, kind="stable")] = np.arange(n)
    base = middles.min() - S / 2
    bands = [int(n - 1 - r) if inverted else int(r) for r in rank]
    limits = {}
    for r in range(n):
        low, high = base + r * S, base + (r + 1) * S
        limits[n - 1 - r if inverted else r] = (high, low) if inverted else (low, high)
    return bands, limits


def apply(scene, m):
    n = len(scene.curves)
    if n < 2:  # with one curve there are no strips
        scene.info["strips"] = "requires at least two curves"
        return
    scales = m.draw("scales")
    levels = [int(v) for v in m.rng.permutation(n)]  # level of each curve, from the bottom
    m.record("levels", levels)
    strips, plan = {}, {}
    owner = scene.rules.owner("place_vertically")
    previous = scene.rules.place_vertically

    def place(scene):
        if owner == "curve-spacing":
            previous(scene)
            scene.runs[owner].record("screen_spacing_overridden", "strips stack centres at fixed intervals"
                                     if scales == "one scale" else "each strip has its own vertical limits")
        if scales == "one scale":
            stack(scene, levels, m)
        return "strips"
    scene.rules.set("strips", "place_vertically", place)

    def make(scene, fig, axes):
        main = axes["main"]
        inverted = scene.spec.limits["y"].inverted
        if scales == "one scale":  # a curve's strip is its place in the stack as drawn
            ranges = [line_range(c, lambda line: line.y) for c in scene.curves]
            bands, plan["limits"] = one_scale_pieces(ranges, inverted)
        else:
            bands = levels
        for band in range(n):
            ax = main.inset_axes((0, band / n, 1, 1 / n), sharex=main, zorder=2)  # under the main axes' texts
            strips[band] = scene.register_axes(strip_name(band), ax)
        for line in scene.spec.lines:
            if line.curve is not None:
                line.axes = strip_name(bands[line.curve])
        right = scene.runs.get("right-scale")
        if right and right.applied:
            names = [strip_name(bands[i]) for i in right.values["curves"][0]]
            right.record("strip_axes", names)
            m.record("overridden_strip_limits", {"axes": names, "reason": "right-scale fits share and place "
                                                "inside each selected strip"})
        for c in scene.curves:  # each strip's data: its whole curve, also where an item cuts the drawn line
            for line in c.lines:
                strips[bands[c.index]].update_datalim(np.column_stack([line.x, line.y]))
        xs = np.concatenate([np.asarray(line.x, float) for c in scene.curves for line in c.lines])
        main.update_datalim([(np.nanmin(xs), 0), (np.nanmax(xs), n)])  # the main limits come from the curves too
        m.record("bands", [int(b) for b in bands])

    def look(scene, fig, axes):
        spec, main = scene.spec, axes["main"]
        lim = spec.limits["y"]
        overridden = {}
        if scales == "one scale" and tuple(lim.margins) != (MARGIN, MARGIN):
            overridden["margins"] = list(lim.margins)
        if any(v is not None for v in lim.limits):
            overridden.update(limits=list(lim.limits), cut=list(lim.cut))
        if overridden:
            overridden["reason"] = ("continuous strips keep equal pieces of the stacked scale" if scales == "one scale"
                                    else "combined-axis limits do not describe individual curve scales")
            m.record("overridden_limits", overridden)
        grid = {k: v for k, v in (spec.grid or {}).items() if k not in ("visible", "which", "axis")}
        right = [axes[name] for name in fixed_axes(scene)]
        for band, ax in strips.items():
            ax.patch.set_visible(False)  # the main axes' face and vertical grid lines show through
            if spec.grid is not None:
                ax.grid(True, axis="y", **grid)
            if spec.minorticks:
                ax.minorticks_on()
            if spec.tick_params:
                ax.tick_params(**spec.tick_params)
            ax.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False, labeltop=False)
            if ax in right:
                ax.yaxis.tick_right()
            elif scales == "one scale":
                ax.set_ylim(*plan["limits"][band])
            else:
                ax.margins(y=MARGIN)  # retain matplotlib's handling of flat curves with default margins
                if tuple(lim.margins) != (MARGIN, MARGIN):
                    low, high = ax.dataLim.intervaly
                    span = high - low
                    ax.set_ylim(low - lim.margins[0] * span, high + lim.margins[1] * span)
                if lim.inverted:
                    ax.invert_yaxis()
        m.record("y_limits", {strip_name(band): list(ax.get_ylim()) for band, ax in strips.items()})
        align_strip_labels(main, [ax for ax in strips.values() if ax not in right])
        if len(right) > 1:
            align_strip_labels(right[0], right[1:])
        for locator in (main.yaxis.set_major_locator, main.yaxis.set_minor_locator):
            locator(NullLocator())  # no ticks of its own: items that set ticks pass it by
        scene.on("draw_labels", finish)  # registered now: after the draw_labels hooks of the draw stage

    def finish(scene, fig, axes):
        """After every item's ticks: the main vertical axis counts strips, without ticks or numbers; each strip keeps
        the ticks whose numbers stay inside it."""
        main = axes["main"]
        # Event labels or a zoom may have required room on an unconstrained scale.
        m.values["y_limits"][0].update({strip_name(band): list(ax.get_ylim()) for band, ax in strips.items()})
        low, high = main.get_ylim()
        main.set_ylim((n, 0) if low > high else (0, n))
        main.yaxis.set_major_locator(FixedLocator(np.arange(n + 1)))
        main.yaxis.set_minor_locator(NullLocator())
        main.tick_params(axis="y", which="both", left=False, right=False, labelleft=False, labelright=False)
        for ax in strips.values():
            if not isinstance(ax.yaxis.get_major_locator(), (NullLocator, InsideStrip)):
                ax.yaxis.set_major_locator(InsideStrip(ax.yaxis.get_major_locator()))

    scene.on("draw_axes", make)
    scene.on("draw_curves", look)


MUTATOR = Mutator(
    number=62, _stream_id=93, key="strips", stage="layout", title="Each curve in its own strip", apply=apply,
    params={"scales": Choice(SCALES)},
)
