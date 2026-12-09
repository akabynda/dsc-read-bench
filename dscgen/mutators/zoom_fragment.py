"""Item 135, zoom-fragment: the piece of a curve around one random event, r of its widths long and not past the ends of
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

from ..draw import event_plot_points
from ..mutator import Mutator
from ..params import Choice, FloatRange
from ..scene import PlotFailed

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


def stretch(line, ev, r):
    """[lo, hi] in °C: r widths of the event around its place, not past the ends of the line's recording."""
    half = r * ev.p["width_K"] / 2
    return max(ev.center - half, float(line.T[0])), min(ev.center + half, float(line.T[-1]))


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


def apply(scene, m):
    events = drawn_events(scene)
    if not events:
        m.record("event", None)
        return
    line, ev = events[int(m.rng.integers(len(events)))]
    m.record("event", [line.index, line.branch, ev.index])
    r, M, frame, arrow = m.draw("length"), m.draw("magnification"), m.draw("frame"), m.draw("arrow")
    lo, hi = stretch(line, ev, r)
    m.record("stretch_C", [lo, hi])
    inside = (line.T >= lo) & (line.T <= hi) & np.isfinite(line.y)
    if inside.sum() < 2:  # a coarse recording may hold one point or none there
        m.record("side", None)
        return
    px, py = scene.units.x(line.T[inside]), line.y[inside]
    x0, x1 = float(px.min()), float(px.max())
    p_lo, p_hi = float(py.min()), float(py.max())
    delta = p_hi - p_lo if p_hi > p_lo else max(abs(p_hi), 1.0) * 1e-6
    piece = M * delta * (1 + 2 * PAD)  # the piece's part of the fragment, main data units
    a = GAP + BAND + EDGE
    chosen = {}

    def side(scene, fig, axes):
        """Above or below the piece: the place where fewer cells are drawn on, then the one that needs the axes
        stretched less. Lines of the main axes are marked as they will be drawn with each choice's limits; lines of
        other axes on the main box, texts, legends and patches as they are drawn now."""
        main = axes["main"]
        renderer = fig.canvas.get_renderer()
        main.get_xlim()  # autoscale x now
        d_lo, d_hi = (float(v) for v in main.dataLim.intervaly)
        span = d_hi - d_lo if d_hi > d_lo else max(abs(d_hi), 1.0) * 1e-6
        lim = scene.spec.limits["y"]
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
        box = main.get_position().bounds
        over = [ax for ax in fig.axes if ax is main or ax.get_position().bounds == box]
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
            raise PlotFailed("zoom-fragment: the axes' limits leave no room above or below the piece")
        drawn, grow, _, where, need = min(options)
        if grow > 0:
            if where == "high":
                lim.margins = (m0, (need - d_hi) / span)
            else:
                lim.margins = ((d_lo - need) / span, m1)
        chosen["where"] = where
        m.record("side", "above" if (where == "high") != lim.inverted else "below")
        m.record("drawn_cells", drawn)
        m.record("margins", list(lim.margins))

    def draw(scene, fig, axes):
        if "where" not in chosen:
            return
        main = axes["main"]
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
        inset = scene.add_inset(AXES, (fx0, fy0, fx1 - fx0, fy1 - fy0))
        inset.set_xlim(*((x1, x0) if main.xaxis_inverted() else (x0, x1)))
        inset.set_ylim(*(ylim[::-1] if main.yaxis_inverted() else ylim))
        inset.axis("off")
        h = line.handle
        inset.plot(px, py, color=line.color, ls=h.get_linestyle(), lw=h.get_linewidth())
        # a patch of the axes' background behind the piece hides what it covers; framed, its edge is dashed
        inset.add_patch(Rectangle((0, 0), 1, 1, transform=inset.transAxes, facecolor=main.get_facecolor(), zorder=0,
                                  clip_on=False,
                                  **({"edgecolor": "black", "ls": "--", "lw": 1} if frame == "yes" else {"lw": 0})))
        top = high != main.yaxis_inverted()  # the far side is the top of the fragment on the screen
        text = inset.text(0.02, 0.98 if top else 0.02, "×" + scene.number(M, 1), transform=inset.transAxes,
                          ha="left", va="top" if top else "bottom", fontsize=FONTSIZE)
        scene.texts.add("other", text, curve=line.index, event=ev)
        m.record("box", [x0, y0, x1, y1])
        if arrow == "yes":  # down (or up) from the fragment to the line where the event's top or Tg point is
            x = float(np.clip(event_plot_points(scene, line, ev)["tg" if ev.is_step else "peak"][0], x0, x1))
            d = np.abs(px - x)
            close = d <= max(0.05 * (x1 - x0), d.min())  # the nearest point at least, on a coarse recording
            head = (x, float(py[close].max() if high else py[close].min()))
            main.annotate("", xy=head, xycoords="data", xytext=(x, y0 if high else y1), textcoords="data",
                          arrowprops={"arrowstyle": "->", "color": "black", "lw": 0.8, "shrinkA": 0, "shrinkB": 2})

    scene.on("draw_curves", side)
    scene.on("draw_labels", draw)


MUTATOR = Mutator(
    number=135, key="zoom-fragment", stage="draw", title="Zoomed piece without axes", apply=apply,
    params={"magnification": FloatRange(lo=1, lo_open=True), "length": FloatRange(lo=1, lo_open=True),
            "frame": Choice(("yes", "no")), "arrow": Choice(("yes", "no"))},
)
