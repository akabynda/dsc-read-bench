"""Item 22, line-breaks: short pieces of each curve's drawn line are not drawn. Only the drawn line is cut, in the layout
stage's `layout_done` callback: the curve's data, the right answers, the label rows and the pixel points are not touched,
so a point that falls into a break is still recorded; the columns `onset_in_break`, `peak_in_break` and `tg_in_break`
tell which points do. The axes keep the limits of the whole curve."""
import numpy as np

from ..boundaries import in_break
from ..feasible import bounded, packed
from ..mutator import Mutator
from ..params import FloatRange, IntRange
from ..scene import PlotFailed


def place_breaks(rng, start, end, lengths):
    """Breaks of the given lengths (K) at random places of [start, end], in order of the lengths, not overlapping: the
    room left is split by sorted uniform numbers. Returns [(a, b)], ascending. If they do not all fit they are packed
    from the start and cut at `end`."""
    free = max(end - start - sum(lengths), 0.0)
    gaps, before = [], 0.0
    for u, d in zip(np.sort(rng.uniform(0, free, len(lengths))), lengths):
        a = start + u + before
        gaps.append((a, min(a + d, end)))
        before += d
    return gaps


def cut_line(x, y, gaps):
    """The line (x ascending) without the open intervals `gaps`, sorted and not overlapping. The line is cut exactly at
    each end of a break (a point is added by linear interpolation), and the pieces are joined by NaN, which matplotlib
    does not draw."""
    if not np.all(np.diff(x) > 0):  # not a left-to-right line: hide the points inside the breaks, nothing more
        y = y.copy()
        for a, b in gaps:
            y[(x > a) & (x < b)] = np.nan
        return x, y
    xs, ys = [], []
    edges = [x[0]] + [v for gap in gaps for v in gap] + [x[-1]]
    for a, b in zip(edges[0::2], edges[1::2]):
        if b <= a:
            continue
        inside = x[(x > a) & (x < b)]
        piece = np.concatenate([[a], inside, [b]])
        if xs:
            xs.append(np.array([np.nan]))
            ys.append(np.array([np.nan]))
        xs.append(piece)
        ys.append(np.interp(piece, x, y))
    if not xs:  # the breaks cover the whole line
        return x[:0], y[:0]
    return np.concatenate(xs), np.concatenate(ys)


def check(settings):
    a, b = settings["number"][1], settings["length"][1]
    if a * b >= 1:
        return f"the breaks together must be shorter than the curve: B of number {a} times B of length {b:g} is {a * b:g} ≥ 1"


def apply(scene, m):
    w = scene.window
    cuts = []
    for c in scene.curves:
        room = float(c.T[-1] - c.T[0]) / w.width
        n = bounded(scene, m, "number", lambda k: k * m.settings["length"][0] < room,
                    "Breaks of minimum length would hide the whole recorded curve", curve=c.index)
        shares = packed(scene, m, "length", n, room, "Reserve the other breaks on the recorded grid", curve=c.index)
        lengths = [share * w.width for share in shares]
        if sum(lengths) >= c.T[-1] - c.T[0]:  # a coarse grid (item 21) can be shorter than the window
            raise PlotFailed(f"curve {c.index}: breaks of {sum(lengths):.3g} K hide the whole recorded curve")
        gaps = place_breaks(m.rng, c.T[0], c.T[-1], lengths)
        m.record("gaps_C", gaps, into=c)
        for line in c.lines:
            for ev in line.drawn_events:
                for kind in ("onset", "peak", "tg"):
                    ev.extra[f"{kind}_in_break"] = in_break(line, ev.truth[f"{kind}_C"])
        cuts.append((c, gaps))
    kept = []

    def cut(scene):
        to_x = scene.units.x  # item 30 has now set the final unit of the lines
        for c, gaps_C in cuts:
            gaps = [(to_x(a), to_x(b)) for a, b in gaps_C]
            for line in scene.spec.lines:
                if line.curve != c.index:
                    continue
                kept.append((line, line.x, line.y))
                line.x, line.y = cut_line(np.asarray(line.x, float), np.asarray(line.y, float), gaps)

    def pin_limits(scene, fig, axes):
        # the axes autoscale to the data they are given: give them the whole curve first
        for line, x, y in kept:
            axes[line.axes].update_datalim(np.column_stack([x, y]))

    scene.on("layout_done", cut)
    scene.on("draw_axes", pin_limits)


MUTATOR = Mutator(
    number=22, _stream_id=29, key="line-breaks", stage="layout", title="Breaks in the line", apply=apply, check=check,
    columns=("onset_in_break", "peak_in_break", "tg_in_break"),
    params={"number": IntRange(lo=1), "length": FloatRange(lo=0, hi=0.5, lo_open=True, hi_open=True)},
)
