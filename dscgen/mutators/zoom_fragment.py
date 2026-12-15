"""Item 101, zoom-fragment: the piece of a curve around one random event, r of its widths long and not past the ends of
its recording, is drawn once more, M times taller and as wide, without axes, on a patch of the axes' background, above
or below that place, where less is drawn; a dashed frame and an arrow from the piece to the line at the event may be
drawn, and "×M" is written at its far side. At draw_curves, test the event labels on each feasible side before
committing the limits. Among placements with room for labels and a direct arrow, favour fewer occupied grid cells
(lines of every axes on the main box, texts, legends, patches), then the smaller extension of the axes. The main
axes' vertical margins grow on that side when the piece does not fit (spec.limits), before the core applies them. The
fragment is an axes without rows (scene.add_inset): it repeats the curve (decisions.md, point 10), and the core flags
the points it covers, which its patch hides."""
from typing import NamedTuple

import numpy as np
from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.legend import Legend
from matplotlib.patches import Rectangle
from matplotlib.text import Text

from ..axes import fixed_axes
from ..draw import AxisLimits, event_plot_points
from ..event_layout import _boxes, _fits, _place, fixed_boxes
from ..event_texts import LAYOUT_SHARE, drawn_view, refit_after_zoom
from ..layout_quality import layout_issue
from ..mutator import Mutator
from ..params import Choice, FloatRange
from ..readability import _Mark, _contact
from ..scene import PlotFailed
from ..texts import STACK_GAP_PT, is_drawn, text_box
from ..zooms import stretch

AXES = "zoom-fragment"
PAD = 0.1          # above and below the piece inside the fragment, share of the piece's range
GAP = 0.04         # minimum between the source and the fragment, share of the axes' height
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
    reason = "zoom-fragment: no clear arrow from the fragment to the event"
    # The last head tried is the event itself. Never save a clipped or out-of-recording target.
    if not x0 <= event[0] <= x1 or not arrow.axes.bbox.contains(*arrow.axes.transData.transform(event)):
        raise PlotFailed(reason)
    layout_issue(scene, "zoom-arrow", reason)
    arrow.xyann = _least_ink(scene, arrow, [x, *starts]), y
    arrow.update_positions(renderer)


def _least_ink(scene, arrow, starts):
    """Keep the real event as the target and minimise shared pixels with event labels across both renders."""
    fig = arrow.figure
    old, y = fig.dpi, arrow.xyann[1]
    hits = np.zeros(len(starts), dtype=int)
    try:
        for dpi in dict.fromkeys((old, scene.panels[0].spec.dpi)):
            fig.set_dpi(dpi)
            layer = RendererAgg(*fig.bbox.size, dpi)
            for label in scene.texts.artists("event texts"):
                if label.get_visible() and label.get_text() and is_drawn(label.get_window_extent(layer)):
                    Text.draw(label, layer)  # omit the label's own arrow
            alpha = np.asarray(layer.buffer_rgba())[:, :, 3]
            rows, cols = np.nonzero(alpha)
            for i, start in enumerate(starts):
                arrow.xyann = start, y
                layer.clear()
                arrow.draw(layer)
                hits[i] += np.count_nonzero(alpha[rows, cols])
    finally:
        fig.set_dpi(old)
    return starts[hits.argmin()]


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


class Placement(NamedTuple):
    drawn: int
    grow: float
    tie: float
    where: str
    need: float
    gap: float
    above: bool


def extra_gap(boxes, fragment, above, gap, height):
    """Move the near edge beyond labels in its path. Reserve the same layout shrinkage as event margins."""
    left, low, right, high = fragment
    cross = [(b, t) for l, b, r, t in boxes if l < right and left < r and b < high + gap and low < t + gap]
    distance = max((t - low if above else high - b for b, t in cross), default=-gap)
    return (distance + gap) / (height * LAYOUT_SHARE)


def label_room(scene, main, corners, arrow, above):
    """Whether the straight arrow fits (None if even the labels fail), and any additional gap to try."""
    fig = main.figure
    renderer = fig.canvas.get_renderer()
    labels = [a for a in scene.texts.artists("event texts") if a.get_visible()
              and np.allclose(a.axes.bbox.bounds, main.bbox.bounds) and is_drawn(a.get_window_extent(renderer))]
    obstacles = fixed_boxes(scene, fig)
    if hasattr(scene.texts, "preview_names"):
        names = scene.texts.preview_names()
        if names:
            obstacles.extend(_boxes(fig, scene.panels[0].spec.dpi, names))
    fragment = np.sort(main.transData.transform(corners), axis=0).ravel()
    gap = STACK_GAP_PT * fig.dpi / 72
    extra = extra_gap(obstacles, fragment, above, gap, main.bbox.height)
    if extra > 0:
        return None, extra
    if not labels:
        return True, 0
    boxes = _boxes(fig, scene.panels[0].spec.dpi, labels)
    obstacles.append(fragment)
    if not _fits(boxes, main.bbox.extents, gap, obstacles):
        shifts = [scene.texts._event_shifts.get(a, 0) for a in labels]
        boxes[:, [1, 3]] -= np.asarray(shifts)[:, None] * fig.dpi / 72
        owners = [scene.texts.owner_detail(a) for a in labels]
        anchors = np.array([a.axes.transData.transform(a.xy) for a in labels])
        up = np.array([a.get_va() == "bottom" for a in labels])
        blocked = [[(y, t) for x, y, r, t in obstacles if l < r and x < end] for l, _, end, _ in boxes]
        shifts = _place(boxes, owners, anchors, up, main.bbox.extents, gap, blocked)
        if shifts is None:
            return None, extra_gap(boxes, fragment, above, gap, main.bbox.height)
        boxes[:, [1, 3]] += shifts[:, None]
    if arrow:
        (x, y), (_, t) = np.sort(main.transData.transform(arrow), axis=0)
        return not any(l < x < r and b < t and y < top for l, b, r, top in boxes), 0
    return True, 0


def under_fragment(parent, inset, renderer):
    """Texts drawn before the inset in the stable z-order of each parent, including strips and twin axes."""
    for artist in sorted(parent.get_children(), key=lambda a: a.get_zorder()):
        if artist is inset:
            return True
        if not artist.get_visible():
            continue
        if isinstance(artist, Axes):
            if (yield from under_fragment(artist, inset, renderer)):
                return True
        elif isinstance(artist, Text):
            yield artist
        elif isinstance(artist, Legend):
            with renderer._draw_disabled():
                artist.draw(renderer)
            yield from artist.findobj(Text)
        elif isinstance(artist, Axis) and parent.axison:
            yield artist.label
            yield artist.offsetText
            for tick in artist._update_ticks():
                if tick.get_visible():
                    yield tick.label1
                    yield tick.label2


def check_cover(scene, fig, inset):
    """The opaque background must not erase a glyph, including labels added after the side was chosen."""
    old = fig.dpi
    patch = inset.patches[0]
    if not (inset.get_visible() and patch.get_visible() and patch.get_facecolor()[3] == 1):
        return
    try:
        for dpi in dict.fromkeys((old, scene.panels[0].spec.dpi)):
            fig.set_dpi(dpi)
            renderer = fig.canvas.get_renderer()
            cover = _Mark(scene.panel, AXES, patch, patch.get_window_extent(renderer))
            for a in under_fragment(fig, inset, renderer):
                if not a.get_visible() or not a.get_text().strip() or not is_drawn(a.get_window_extent(renderer)):
                    continue
                mark = _Mark(scene.panel, "label", a, text_box(a, renderer))
                if point := _contact(cover, mark):
                    raise PlotFailed(f"zoom-fragment: panel {scene.panel} hides {a.get_text()!r} at {dpi:g} dpi {point} px")
    finally:
        fig.set_dpi(old)


def select_side(options, candidate, check):
    """Keep the original gap whenever either side works. The final fit can still use alternate formats."""
    fallback = options[0]
    for attempt in range(2):
        wider = []
        fit = None
        for opt in options:
            straight, extra = check(opt)
            if straight:
                return opt
            if straight is False:
                fit = fit or opt  # the arrow can start elsewhere along the edge
            elif not attempt and extra > 0:
                wider.append((opt.where, GAP + extra, opt.tie))
        if fit:
            return fit
        options = sorted(opt for args in wider if (opt := candidate(*args)))
    return fallback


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
    chosen = {}

    def edges(high, gap, F):
        if high:
            start = p_hi + gap * F
            return start, start + piece + BAND * F
        start = p_lo - gap * F
        return start - piece - BAND * F, start

    def arrow_points(high, y0, y1):
        event = event_plot_points(scene, line, ev)["tg" if ev.is_step else "peak"]
        x = float(np.clip(event[0], x0, x1))
        d = np.abs(px - x)
        close = d <= max(0.05 * (x1 - x0), d.min())  # the nearest point at least, on a coarse recording
        head = (x, float(py[close].max() if high else py[close].min()))
        return event, head, (x, y0 if high else y1)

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

        def candidate(where, gap, tie=None):
            a = gap + BAND + EDGE
            if a >= 1:
                return
            if where == "high":
                need, now, explicit = (p_hi + piece - a * now_lo) / (1 - a), now_hi, l1 is not None
            else:
                need, now, explicit = (p_lo - piece - a * now_hi) / (1 - a), now_lo, l0 is not None
            grow = max(need - now, 0.0) if where == "high" else max(now - need, 0.0)
            if explicit and grow <= 1e-12 * span:  # roundoff at the exact magnification bound
                need, grow = now, 0.0
            if grow > 0 and explicit:
                return  # an explicit limit on that side leaves no room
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
            y0, y1 = edges(where == "high", gap, F)
            c0, c1 = (int(np.clip(v, 0, CELLS)) for v in sorted(X(np.array([x0, x1]))))
            r0, r1 = (int(np.clip(v, 0, CELLS)) for v in sorted(Y([y0, y1])))
            if tie is None:
                tie = float(m.rng.random())
            above = (where == "high") != lim.inverted
            return Placement(int(grid[r0:r1, c0:c1].sum()), grow, tie, where, need, gap, above)

        options = sorted(opt for where in ("high", "low") if (opt := candidate(where, GAP)))
        if not options:
            raise PlotFailed(f"zoom-fragment: {line.axes_name} ({reason}) leaves no room "
                             f"above or below the piece at ×{M:g}")

        def grow_to_fit(opt):
            where, need = opt.where, opt.need
            m0, m1 = lim.margins
            a = opt.gap + BAND + EDGE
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
        selected = options[0]
        labels = scene.texts.artists("event texts")
        if labels or hasattr(scene.texts, "preview_names") or boxes:
            # A larger scale can require more room opposite the fragment. Check the refitted limits and
            # restore every scale and offset touched by refit_after_zoom before considering a different side.
            margins = [(s, s.margins) for s in (*scene.spec.limits.values(), lim)]
            scales = [(ax, ax.get_ylim(), ax.get_autoscaley_on()) for ax in axes.values() if ax is not axes["main"]]
            positions = [(a, a.xyann) for a in labels]
            shifts = scene.texts._event_shifts.copy()
            current = None

            def use(opt):
                nonlocal current
                if opt is current:
                    return
                if current and current.grow:
                    for scale, values in margins:
                        scale.margins = values
                    for ax, limits, auto in scales:
                        ax.set_ylim(limits, auto=auto)
                    for a, xy in positions:
                        a.xyann = xy
                    scene.texts._event_shifts = shifts.copy()
                current = opt
                if opt.grow:
                    grow_to_fit(opt)

            def check(opt):
                use(opt)
                with drawn_view(scene, axes["main"]):
                    high = opt.where == "high"
                    y0, y1 = edges(high, opt.gap, abs(np.diff(main.get_ylim())[0]))
                    path = arrow_points(high, y0, y1)[1:] if arrow == "yes" else None
                    return label_room(scene, main, ((x0, y0), (x1, y1)), path, opt.above)

            selected = select_side(options, candidate, check)
            use(selected)
        elif selected.grow:
            grow_to_fit(selected)
        chosen["where"] = selected.where
        chosen["gap"] = selected.gap
        m.record("side", "above" if selected.above else "below")
        m.record("gap", float(selected.gap))
        m.record("drawn_cells", selected.drawn)
        m.record("margins", list(lim.margins))

    def draw(scene, fig, axes):
        if "where" not in chosen:
            return
        main = axes[line.axes_name]
        y_lo, y_hi = sorted(main.get_ylim())
        F = y_hi - y_lo
        high = chosen["where"] == "high"
        gap = chosen["gap"]
        band = BAND * F
        y0, y1 = edges(high, gap, F)
        if high:
            ylim = (p_lo - PAD * delta, p_hi + PAD * delta + band / M)
        else:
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
            event, head, start = arrow_points(high, y0, y1)
            mark = main.annotate("", xy=head, xycoords="data", xytext=start, textcoords="data",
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
        if draw:
            finish = draw(scene, fig, axes)

            def check(scene, fig, axes):
                if finish:
                    finish(scene, fig, axes)
                check_cover(scene, fig, axes[AXES])

            scene.on("draw_final", check)

    scene.on("draw_curves", select)
    scene.on("draw_labels", label)


MUTATOR = Mutator(
    number=101, _stream_id=135, key="zoom-fragment", stage="draw", title="Zoomed piece without axes", apply=apply,
    params={"magnification": FloatRange(lo=1, lo_open=True), "length": FloatRange(lo=1, lo_open=True),
            "frame": Choice(("yes", "no")), "arrow": Choice(("yes", "no"))},
)
