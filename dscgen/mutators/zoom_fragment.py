"""Item 101, zoom-fragment: the piece of a curve around one random event, r of its widths long and not past the ends of
its recording, is drawn once more, M times taller and as wide, without axes, on a patch of the axes' background, above
or below that place, where less is drawn; a dashed frame and an arrow from the piece to the line at the event may be
drawn, and "×M" is written at its far side. The side is chosen once the main axes' data are drawn (draw_curves): of the
two places right above and right below the piece, the one where fewer cells of a grid over the axes are drawn on (lines
of every axes on the main box, texts, legends, patches), then the one that needs the axes stretched less. The main
axes' vertical margins grow on that side when the piece does not fit (spec.limits), before the core applies them. The
fragment is an axes without rows (scene.add_inset): it repeats the curve (decisions.md, point 10), and the core flags
the points it covers, which its patch hides."""
import numpy as np
from matplotlib.patches import Rectangle

from ..axes import fixed_axes
from ..draw import AxisLimits, event_plot_points
from ..event_texts import refit_after_zoom
from ..mutator import Mutator
from ..params import Choice, FloatRange
from ..scene import PlotFailed
from ..texts import text_box
from ..zooms import stretch

AXES = "zoom-fragment"
PAD = 0.1          # above and below the piece inside the fragment, share of the piece's range
GAP = 0.04         # between the piece on the curve and the fragment, share of the axes' height
BAND = 0.05        # for the "×M" text at the fragment's far side, share of the axes' height
EDGE = 0.02        # between the fragment and the frame, share of the axes' height
FONTSIZE = 9
CELLS = 200        # the grid over the axes on which what is drawn is marked, cells per side


def drawn_events(scene):
    """(line, event) for every drawn event of the lines drawn on the main axes: curves and their branches."""
    on_main = {(line.curve, line.branch) for line in scene.spec.lines if line.curve is not None and line.axes == "main"}
    return [(line, ev) for c in scene.curves for line in c.lines if (c.index, line.branch) in on_main
            for ev in line.drawn_events]


def mark_line(grid, X, Y):
    """Mark the cells a polyline passes, X and Y in cells (points every half cell along each segment)."""
    f = np.column_stack([X, Y])
    f = f[np.all(np.isfinite(f), axis=1)]
    if len(f) > 1:
        n = np.maximum(np.ceil(np.abs(np.diff(f, axis=0)).max(axis=1) * 2), 1).astype(int)
        i = np.repeat(np.arange(len(n)), n)
        t = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + 1) / np.repeat(n, n)
        f = np.concatenate([f[:1], f[i] + t[:, None] * (f[i + 1] - f[i])])
    ok = np.all((f >= 0) & (f < CELLS), axis=1)
    cells = f[ok].astype(int)
    grid[cells[:, 1], cells[:, 0]] = True


def clear_arrow(scene, arrow, event, x0, x1):
    """Keep the arrowhead at the event and try other starts along the fragment's near edge."""
    fig = arrow.figure
    renderer = fig.canvas.get_renderer()
    boxes = [text_box(a, renderer).padded(fig.dpi / 72) for a in scene.texts.artists("event texts")
             if a.get_visible() and a.get_text()]
    if not boxes:
        return
    x, y = arrow.xyann
    starts = sorted(np.linspace(x0, x1, 21), key=lambda v: abs(v - x))
    for head in (arrow.xy, event):
        arrow.xy = head
        for start in [x, *starts]:
            arrow.xyann = start, y
            arrow.update_positions(renderer)
            path = arrow.arrow_patch.get_path().transformed(arrow.arrow_patch.get_transform())
            if not any(path.intersects_bbox(b, filled=False) for b in boxes):
                return
    raise PlotFailed("zoom-fragment: no clear arrow from the fragment to the event")


def fixed_limits(scene, line):
    """Only axes with two fixed ends constrain the maximum magnification."""
    strips = scene.runs.get("strips")
    if line.axes_name in fixed_axes(scene):
        reason = "fixed right scale"
    elif strips and strips.values.get("scales") == ["one scale"]:
        reason = "fixed one scale"
    elif line.axes_name == "main" and None not in scene.spec.limits["y"].limits:
        return "explicit limits", scene.spec.limits["y"].limits
    else:
        return None, None
    return reason, sorted(scene.axes[line.axes_name].get_ylim())


def samples(line, ev, length):
    lo, hi = stretch(line, ev, length)
    return (line.T >= lo) & (line.T <= hi) & np.isfinite(line.y)


def max_factor(line, ev, length, limits):
    if limits is None:
        return np.inf
    low, high = limits
    y = line.y[samples(line, ev, length)]
    if len(y) < 2:
        return np.inf  # not yet enough points: restrict the lower length separately
    room = max(high - y.max(), y.min() - low) - (GAP + BAND + EDGE) * (high - low)
    span = np.ptp(y)
    if not span:
        return np.inf if room >= 0 else 0.0
    return float(room / ((1 + 2 * PAD) * span))


def boundary(lo, hi, allowed):
    """Find the last true (or first false) float at a monotone transition in [lo, hi]."""
    while True:
        mid = lo + (hi - lo) / 2
        if mid in (lo, hi):
            return lo, hi
        if allowed(mid):
            lo = mid
        else:
            hi = mid


def choose(scene, m, events):
    candidates, constraints = [], {}
    first, last = m.settings["length"]
    minimum, maximum = m.settings["magnification"]
    for line, ev in events:
        reason, limits = fixed_limits(scene, line)
        if reason:
            constraints[line.axes_name] = reason
        lo, hi = first, last
        if samples(line, ev, last).sum() < 2:
            continue
        if samples(line, ev, first).sum() < 2:
            _, lo = boundary(first, last, lambda r: samples(line, ev, r).sum() < 2)
        # Longer stretches contain every previous finite sample, including after clipping at either
        # recording end. Their range cannot decrease and neither free interval can grow.
        if max_factor(line, ev, lo, limits) < minimum:
            continue
        if max_factor(line, ev, hi, limits) < minimum:
            hi, _ = boundary(lo, hi, lambda r: max_factor(line, ev, r, limits) >= minimum)
        candidates.append((line, ev, lo, hi, limits))
    if not candidates:
        if not any(samples(line, ev, last).sum() >= 2 for line, ev in events):
            m.record("event", None)
            m.record("side", None)
            m.record("reason", "fewer than two recorded samples on every allowed stretch")
            return
        why = ", ".join(f"{ax} ({reason})" for ax, reason in constraints.items())
        raise PlotFailed(f"zoom-fragment: {why} leaves no room above or below any event "
                         f"at length [{first:g}, {last:g}] and magnification [{minimum:g}, {maximum:g}]")
    m.record("eligible_events", len(candidates))
    if constraints:
        m.record("constraints", constraints)
    line, ev, lo, hi, limits = candidates[int(m.rng.integers(len(candidates)))]
    m.record("event", [line.index, line.branch, ev.index])
    scope = dict(axis=line.axes_name, curve=line.index, branch=line.branch, event=ev.index)
    reason = constraints.get(line.axes_name, "the current scale")
    bounds = ["include at least two finite samples"] if lo > first else []
    if hi < last:
        bounds.append(f"fit the minimum magnification on {reason}")
    if bounds:
        lo, hi = scene.rules.constrain(AXES, "length", (first, last), (lo, hi), " and ".join(bounds), **scope)
    m.record("length_range", [lo, hi])
    length = float(m.rng.uniform(lo, hi))
    m.record("length", length)
    minimum, cap = scene.rules.constrain(AXES, "magnification", (minimum, maximum),
                                         (minimum, max_factor(line, ev, length, limits)),
                                         f"fit above or below the event on {reason}", length=length, **scope)
    m.record("magnification_range", [minimum, cap])
    factor = float(m.rng.uniform(minimum, cap))
    m.record("magnification", factor)
    return line, ev, length, factor


def prepare(scene, m, events, fig, axes):
    selected = choose(scene, m, events)
    if selected is None:
        return
    line, ev, r, M = selected
    frame, arrow = m.draw("frame"), m.draw("arrow")
    lo, hi = stretch(line, ev, r)
    m.record("stretch_C", [lo, hi])
    inside = samples(line, ev, r)
    px, py = scene.units.x(line.T[inside]), line.y[inside]
    x0, x1 = float(px.min()), float(px.max())
    p_lo, p_hi = float(py.min()), float(py.max())
    delta = p_hi - p_lo  # even on a flat recording the label band gives the fragment a nonzero height
    piece = M * delta * (1 + 2 * PAD)  # the piece's part of the fragment, main data units
    a = GAP + BAND + EDGE
    chosen = {}

    def side(scene, fig, axes):
        """Above or below the piece: the place where fewer cells are drawn on, then the one that needs the axes
        stretched less. Lines of the main axes are marked as they will be drawn with each choice's limits; lines of
        other axes on the main box, texts, legends and patches as they are drawn now."""
        main = axes[line.axes_name]
        renderer = fig.canvas.get_renderer()
        main.get_xlim()  # autoscale x now
        d_lo, d_hi = (float(v) for v in main.dataLim.intervaly)
        span = d_hi - d_lo if d_hi > d_lo else max(abs(d_hi), 1.0) * 1e-6
        lim = scene.spec.limits["y"]
        reason, fixed_limits_y = fixed_limits(scene, line)
        if main is not axes["main"]:
            # The container counts strips, whereas delta and piece are in the line's own data units.
            low, high = sorted(main.get_ylim())
            lim = AxisLimits(margins=((d_lo - low) / span, (high - d_hi) / span),
                             limits=fixed_limits_y or (None, None), inverted=main.yaxis_inverted())
        m0, m1 = lim.margins
        l0, l1 = lim.limits
        now_lo = d_lo - m0 * span if l0 is None else l0
        now_hi = d_hi + m1 * span if l1 is None else l1
        need_hi = (p_hi + piece - a * now_lo) / (1 - a)  # the fragment fits above when the top reaches this
        need_lo = (p_lo - piece - a * now_hi) / (1 - a)
        bbox = main.get_window_extent(renderer)

        def to_cells_x(X):  # display pixels -> cells
            return (np.asarray(X, float) - bbox.x0) / bbox.width * CELLS

        def to_cells_y(Y):
            return (np.asarray(Y, float) - bbox.y0) / bbox.height * CELLS

        fixed = np.zeros((CELLS, CELLS), bool)  # what does not move with the main axes' vertical limits
        over = [ax for ax in axes.values() if ax.get_visible() and ax.bbox.overlaps(bbox)]
        for ax in over:
            if ax is not main:
                for h in ax.get_lines():
                    D = ax.transData.transform(np.asarray(h.get_xydata(), float))
                    mark_line(fixed, to_cells_x(D[:, 0]), to_cells_y(D[:, 1]))
        boxes = [t.get_window_extent(renderer) for ax in over for t in ax.texts if t.get_visible() and t.get_text()]
        boxes += [ax.get_legend().get_window_extent(renderer) for ax in over if ax.get_legend() is not None]
        boxes += [pt.get_window_extent(renderer) for ax in over for pt in ax.patches if pt.get_visible()]
        for b in boxes:
            c0, c1 = (int(np.clip(v, 0, CELLS)) for v in sorted(to_cells_x(np.array([b.x0, b.x1]))))
            r0, r1 = (int(np.clip(v, 0, CELLS)) for v in sorted(to_cells_y(np.array([b.y0, b.y1]))))
            fixed[r0:r1 + 1, c0:c1 + 1] = True

        def X(x):  # data -> cells: the horizontal limits are those drawn now
            x = np.asarray(x, float)
            return to_cells_x(main.transData.transform(np.column_stack([x, np.zeros_like(x)]))[:, 0])

        options = []
        for where, need, now, explicit in (("high", need_hi, now_hi, l1 is not None),
                                           ("low", need_lo, now_lo, l0 is not None)):
            grow = max(need - now, 0.0) if where == "high" else max(now - need, 0.0)
            if explicit and grow <= 1e-12 * span:  # roundoff at the exact magnification bound
                need, grow = now, 0.0
            if grow > 0 and explicit:
                continue  # an explicit limit on that side leaves no room
            lo_y = min(now_lo, need) if where == "low" else now_lo
            hi_y = max(now_hi, need) if where == "high" else now_hi
            F = hi_y - lo_y

            def Y(y, lo_y=lo_y, F=F):  # data -> cells with this choice's limits
                share = (np.asarray(y, float) - lo_y) / F
                return (1 - share if lim.inverted else share) * CELLS

            grid = fixed.copy()
            for h in main.get_lines():
                x, y = (np.asarray(v, float) for v in h.get_data())
                mark_line(grid, X(x), Y(y))
            y0, y1 = ((p_hi + GAP * F, p_hi + GAP * F + piece + BAND * F) if where == "high" else
                      (p_lo - GAP * F - piece - BAND * F, p_lo - GAP * F))
            c0, c1 = (int(np.clip(v, 0, CELLS)) for v in sorted(X(np.array([x0, x1]))))
            r0, r1 = (int(np.clip(v, 0, CELLS)) for v in sorted(Y([y0, y1])))
            options.append((int(grid[r0:r1, c0:c1].sum()), grow, float(m.rng.random()), where, need))
        if not options:
            raise PlotFailed(f"zoom-fragment: {line.axes_name} ({reason}) leaves no room "
                             f"above or below the piece at ×{M:g}")
        drawn, grow, _, where, need = min(options)
        if grow > 0:
            # Growing one margin can leave too few points for the texts at the opposite edge.
            # A larger opposite margin in turn increases the fragment's fractional padding.
            for _ in range(8):
                if where == "high":
                    lim.margins = (m0, (need - d_hi) / span)
                else:
                    lim.margins = ((d_lo - need) / span, m1)
                if main is not axes["main"]:
                    limits = lim.resolve(d_lo, d_hi)
                    main.set_ylim(limits[::-1] if lim.inverted else limits)
                refit_after_zoom(scene)
                if main is not axes["main"]:
                    low, high = sorted(main.get_ylim())
                    lim.margins = ((d_lo - low) / span, (high - d_hi) / span)
                m0, m1 = lim.margins
                low, high = lim.resolve(d_lo, d_hi)
                if where == "high":
                    need = (p_hi + piece - a * low) / (1 - a)
                    if need <= high + 1e-12 * span:
                        break
                else:
                    need = (p_lo - piece - a * high) / (1 - a)
                    if need >= low - 1e-12 * span:
                        break
            else:
                raise PlotFailed("zoom-fragment: event labels and fragment could not fit together")
        chosen["where"] = where
        m.record("side", "above" if (where == "high") != lim.inverted else "below")
        m.record("drawn_cells", drawn)
        m.record("margins", list(lim.margins))

    def draw(scene, fig, axes):
        if "where" not in chosen:
            return
        main = axes[line.axes_name]
        y_lo, y_hi = sorted(main.get_ylim())
        F = y_hi - y_lo
        high = chosen["where"] == "high"
        band = BAND * F
        if high:
            y0 = p_hi + GAP * F
            y1 = y0 + piece + band
            ylim = (p_lo - PAD * delta, p_hi + PAD * delta + band / M)
        else:
            y1 = p_lo - GAP * F
            y0 = y1 - piece - band
            ylim = (p_lo - PAD * delta - band / M, p_hi + PAD * delta)
        to_axes = lambda xy: main.transAxes.inverted().transform(main.transData.transform(xy))  # noqa: E731
        (fx0, fy0), (fx1, fy1) = np.sort(to_axes([[x0, y0], [x1, y1]]), axis=0)
        if min(fx0, fy0) < -1e-12 or max(fx1, fy1) > 1 + 1e-12:
            raise PlotFailed(f"zoom-fragment: piece at ×{M:g} does not fit inside {line.axes_name}")
        inset = scene.add_inset(AXES, (fx0, fy0, fx1 - fx0, fy1 - fy0), axes=line.axes_name)
        inset.set_xlim(*((x1, x0) if main.xaxis_inverted() else (x0, x1)))
        inset.set_ylim(*(ylim[::-1] if main.yaxis_inverted() else ylim))
        inset.axis("off")
        h = line.handle
        inset.plot(px, py, color=line.color, ls=h.get_linestyle(), lw=h.get_linewidth())
        # a patch of the axes' background behind the piece hides what it covers; framed, its edge is dashed
        inset.add_patch(Rectangle((0, 0), 1, 1, transform=inset.transAxes, facecolor=axes["main"].get_facecolor(), zorder=0,
                                  clip_on=False,
                                  **({"edgecolor": "black", "ls": "--", "lw": 1} if frame == "yes" else {"lw": 0})))
        top = high != main.yaxis_inverted()  # the far side is the top of the fragment on the screen
        text = inset.text(0.02, 0.98 if top else 0.02, "×" + scene.number(M, 1), transform=inset.transAxes,
                          ha="left", va="top" if top else "bottom", fontsize=FONTSIZE)
        scene.texts.add("other", text, curve=line.index, event=ev)
        m.record("box", [x0, y0, x1, y1])
        if arrow == "yes":  # down (or up) from the fragment to the line where the event's top or Tg point is
            event = event_plot_points(scene, line, ev)["tg" if ev.is_step else "peak"]
            x = float(np.clip(event[0], x0, x1))
            d = np.abs(px - x)
            close = d <= max(0.05 * (x1 - x0), d.min())  # the nearest point at least, on a coarse recording
            head = (x, float(py[close].max() if high else py[close].min()))
            mark = main.annotate("", xy=head, xycoords="data", xytext=(x, y0 if high else y1), textcoords="data",
                                 arrowprops={"arrowstyle": "->", "color": "black", "lw": 0.8,
                                             "shrinkA": 0, "shrinkB": 2})
            return lambda scene, fig, axes: clear_arrow(scene, mark, event, x0, x1)

    side(scene, fig, axes)
    return draw


def apply(scene, m):
    events = drawn_events(scene)
    if not events:
        m.record("event", None)
        return
    # Keep the original draw_labels order while deferring the draw until every scale has its real bounds.
    draw = None

    def select(scene, fig, axes):
        nonlocal draw
        draw = prepare(scene, m, events, fig, axes)

    def label(scene, fig, axes):
        finish = draw and draw(scene, fig, axes)
        if finish:
            scene.on("draw_final", finish)

    scene.on("draw_curves", select)
    scene.on("draw_labels", label)


MUTATOR = Mutator(
    number=101, _stream_id=135, key="zoom-fragment", stage="draw", title="Zoomed piece without axes", apply=apply,
    params={"magnification": FloatRange(lo=1, lo_open=True), "length": FloatRange(lo=1, lo_open=True),
            "frame": Choice(("yes", "no")), "arrow": Choice(("yes", "no"))},
)
