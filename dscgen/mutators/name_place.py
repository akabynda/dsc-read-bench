"""Item 67, name-place: where the curve names show is drawn from a list, one for the plot, a lone curve's too (it is
first given a name in one of the core's formats, Curve 1, Sample A or 1, drawn on this item's stream, unless item 68
names it). The core draws the legend (`spec.names = "legend"`, here always with a legend) and no names (`"none"`); every
other place is drawn here (`"custom"`) as texts of the group "curve names", each registered with its curve. Names are
black, as item 71 leaves them when it is off (the core's own "start" and "end" places draw them in the curve's color).

Names meeting at one end of the curves (start, end, letters) are stacked here in the screen order of their curves'
points, near them, as the names right of the frame are; names above or aside are kept apart by the core once the
layout is final (`scene.texts.separate`, registered as text_at_curve registers its texts; an aside name's line is
drawn on its own, so that only the text is measured). Only a visible, anchored name above or beside a curve may
overhang the frame in a warned plot. Names right of
the frame are moved apart here, and the title is wrapped again to fit beside them. The label sync runs at layout_done,
once the names are final (item 68 changes them): `curve.label` is the name wherever it is drawn and "" with "none",
and the legend lists the curves only for the legend and the letters."""
from ..names import name_unnamed, text_box, cell, fit_title, fixed_legend
import numpy as np
from matplotlib.legend_handler import HandlerBase, HandlerLine2D
from matplotlib.lines import Line2D
from matplotlib.text import Annotation, Text
from matplotlib.transforms import Bbox

from ..event_layout import _boxes
from ..layout_quality import layout_issue
from ..mutator import Mutator
from ..params import Choice
from ..scene import PlotFailed
from ..stages import CORNERS, letters
from ..marks import start_index
from ..texts import is_drawn

PLACES = ("legend", "none", "start", "end", "above", "outside right", "aside with a line", "letters")
IN_LEGEND = ("legend", "letters")
LEGEND_FONTSIZE = 8       # the core's legend
GAP_PT = 4.0              # between a name and its curve, or the frame
ASIDE_PT = (16.0, 28.0)   # a name aside: how far from its point on the curve, along x and along y
STAGGER_PT = 20.0         # names aside: every other pair of neighbours this much further along y
LEADER = {"arrowstyle": "-", "color": "black", "lw": 0.6, "shrinkA": 2, "shrinkB": 0}
TOLERANCE_PX = 0.5        # a name this close to the frame or another name still fits
NEAR_HEIGHTS = 2.0        # a name at an end stands at most this many of its heights from its curve's point
MANY_CURVES = 8           # warn above this many curves with names at the ends


class LetterHandler(HandlerBase):
    """A curve's letter in the legend, in place of its line sample; nothing when the letters are the names themselves
    (`empty`); a line that is not a curve keeps its sample. The letter is registered as a curve name of its curve."""

    def __init__(self, scene, marks):
        super().__init__()
        self.scene, self.marks, self.empty = scene, marks, False
        self.line = HandlerLine2D()

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        i = next((k for k, h in enumerate(self.scene.line_handles) if h is orig_handle), None)
        curve = None if i is None else self.scene.spec.lines[i].curve
        if curve is None:
            return self.line.create_artists(legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans)
        if self.empty:
            return [Text(0, 0, "")]  # matplotlib needs an artist: an empty text in place of the sample
        text = Text(-xdescent + width / 2, (height - ydescent) / 2, self.marks[curve], ha="center", va="center",
                    fontsize=fontsize, transform=trans)  # the middle of the sample's box, as HandlerLine2D puts it
        self.scene.texts.add("curve names", text, curve)
        return [text]


def keep_apart(scene, artist, c, up):
    """Register a name of curve c, with the group's style set first so that it is measured as drawn, to be kept apart
    from earlier names by the core once the layout is final, moving up or down (scene.texts.separate)."""
    if scene.texts.styles["curve names"]:
        artist.set(**scene.texts.styles["curve names"])
    scene.texts.add("curve names", artist, c)
    return scene.texts.keep_apart("curve names", artist, up)


def inverted(scene, c, which):
    from ..texts import _inverted
    return _inverted(scene, c.axes_name, which)


def on_line(c, share):
    """The point of the noise-free curve at the share of its x range."""
    x = c.x[0] + share * (c.x[-1] - c.x[0])
    return x, float(np.interp(x, c.x, c.y_clean))


def name_above(scene, fig, ax, c, ann, up=None):
    """Put the name above the highest point, on the screen, of the drawn line under it, kept inside the frame along x;
    under the lowest point there when the frame leaves no room above (or as `up` says, once decided). Returns True for
    above."""
    renderer = fig.canvas.get_renderer()
    ax.get_xlim(), ax.get_ylim()  # autoscale now: transData uses stale limits until they are read
    to_screen = ax.transData.transform
    ok = np.isfinite(c.y)
    line = to_screen(np.column_stack([c.x[ok], c.y[ok]]))
    x = ann.xy[0]
    xd = to_screen((x, ann.xy[1]))[0]
    box = text_box(ann, renderer)
    half = box.width / 2
    centre = float(np.clip(xd, ax.bbox.x0 + half, ax.bbox.x1 - half))
    under = line[np.abs(line[:, 0] - centre) <= half]
    if not len(under):
        under = line[[np.argmin(np.abs(line[:, 0] - centre))]]
    gap = GAP_PT * fig.dpi / 72
    top, bottom = under[:, 1].max(), under[:, 1].min()
    room = top + gap + box.height <= ax.bbox.y1 if up is None else up
    at = top if room else bottom
    ann.xy = (x, float(ax.transData.inverted().transform((xd, at))[1]))
    ann.xyann = ((centre - xd) * 72 / fig.dpi, GAP_PT if room else -GAP_PT)
    ann.set_va("bottom" if room else "top")
    return room


def name_aside(scene, fig, ax, c, share, rank):
    """The name off the curve, toward the middle of the plot along x, with a thin line to its point on the noise-free
    curve. Neighbours along x (ranks r, r + 1) stand on opposite sides on the screen, above for even ranks, and every
    other pair STAGGER_PT further off, so that names wider than their spacing do not meet; a name goes to the other
    side when the frame leaves it no room. The name is a text without a line, so that the core keeps it apart from
    others by its own box; the line is an empty annotation of its own, from the same point, which `lead` points at
    the name once it has moved. Returns (name, line)."""
    x, y = on_line(c, share)
    leftward = (share > 0.5) != inverted(scene, c, "x")
    dx, rise = (-ASIDE_PT[0] if leftward else ASIDE_PT[0]), ASIDE_PT[1] + STAGGER_PT * ((rank // 2) % 2)
    ann = ax.annotate(c.name, xy=(x, y), xytext=(dx, rise), textcoords="offset points",
                      ha="right" if dx < 0 else "left", va="bottom")
    if scene.texts.styles["curve names"]:
        ann.set(**scene.texts.styles["curve names"])
    ax.get_xlim(), ax.get_ylim()  # autoscale now
    at = ax.transData.transform((x, y))[1]
    need = rise * fig.dpi / 72 + text_box(ann, fig.canvas.get_renderer()).height
    up = rank % 2 == 0
    if up and at + need > ax.bbox.y1 or not up and at - need < ax.bbox.y0:
        up = not up
    ann.xyann = (dx, rise if up else -rise)
    ann.set_va("bottom" if up else "top")
    line = ax.annotate("", xy=(x, y), xytext=ann.xyann, textcoords="offset points", arrowprops=dict(LEADER))
    return keep_apart(scene, ann, c, up), line


def lead(pairs):
    """Keep the original anchor. A strip may have shrunk during layout: fit the rise on the roomier side."""
    for name, line in pairs:
        ax, fig = name.axes, name.figure
        if any(ax in parent.child_axes and ax.get_shared_x_axes().joined(ax, parent) for parent in fig.axes):
            box = text_box(name, fig.canvas.get_renderer())
            if box.y0 < ax.bbox.y0 or box.y1 > ax.bbox.y1:
                dx, dy = name.xyann
                y = ax.transData.transform(name.xy)[1]
                above, below = ax.bbox.y1 - y, y - ax.bbox.y0
                room = (max(above, below) - box.height) * 72 / fig.dpi
                rise = min(abs(dy), room - GAP_PT)
                if rise >= GAP_PT:
                    name.xyann = dx, rise if above >= below else -rise
                    name.set_va("bottom" if above >= below else "top")
        line.xyann = name.xyann


def name_outside_right(scene, ax, c):
    """The name right of the frame, at the height of the right end of the noise-free curve on the screen."""
    right = 0 if inverted(scene, c, "x") else -1
    ann = ax.annotate(c.name, xy=(1, float(c.y_clean[right])), xycoords=("axes fraction", "data"),
                      xytext=(GAP_PT + 2, 0), textcoords="offset points", ha="left", va="center",
                      annotation_clip=False)
    if scene.texts.styles["curve names"]:
        ann.set(**scene.texts.styles["curve names"])
    return scene.texts.add("curve names", ann, c)


def stack(fig, placed, frame=None):
    """Move texts anchored (va center) at points apart along y, in the screen order of their points. placed:
    [(text, axes, s)], the anchor's y in the axes' data; each text would stand s·(half its height + a gap) from its
    point (s = 1 above, -1 below, 0 on it). Texts whose boxes would overlap form a group, stacked in the order of their
    points with a gap and centred on the mean of their places, moved into `frame` (a box on the screen) if given and
    the group fits it."""
    renderer = fig.canvas.get_renderer()
    gap = 2.0 * fig.dpi / 72
    items = []  # (point, place, height, text), screen pixels
    for ann, ax, s in placed:
        ax.get_xlim(), ax.get_ylim()
        point = ax.transData.transform((ax.get_xlim()[0], ann.xy[1]))[1]
        h = text_box(ann, renderer).height
        items.append((point, point + s * (h / 2 + gap), h, ann))
    items.sort(key=lambda t: t[0])

    def size(group):
        return sum(it[2] for it in group) + gap * (len(group) - 1)

    def centre(group):
        middle = np.mean([it[1] for it in group])
        if frame is not None and size(group) <= frame.height:
            middle = float(np.clip(middle, frame.y0 + size(group) / 2, frame.y1 - size(group) / 2))
        return middle

    groups = []
    for item in items:
        groups.append([item])
        while len(groups) > 1 and centre(groups[-2]) + size(groups[-2]) / 2 + gap > \
                centre(groups[-1]) - size(groups[-1]) / 2:
            groups[-2:] = [groups[-2] + groups[-1]]
    for group in groups:
        y = centre(group) - size(group) / 2
        for point, _, h, ann in group:
            ann.xyann = (ann.xyann[0], (y + h / 2 - point) * 72 / fig.dpi)
            y += h + gap


def spread(fig, placed):
    """Names right of the frame, [(text, axes)] anchored at their heights: stacked on their anchors (stack)."""
    stack(fig, [(ann, ax, 0) for ann, ax in placed])


def name_at_end(scene, ax, c, text, end):
    """A name at the curve's start or end of recording (start: the left end on heating), anchored at the end's point
    (va center), running inward from its x; stack moves it beside the point. Returns (text, at the left)."""
    i = start_index(c.x, c.direction)
    if end == "end":
        i = len(c.x) - 1 - i
    y = c.y if np.isfinite(c.y[i]) else c.y_clean
    at_left = (i == 0) != inverted(scene, c, "x")
    ann = ax.annotate(text, xy=(c.x[i], y[i]), xytext=(0, 0), textcoords="offset points",
                      ha="left" if at_left else "right", va="center")
    if scene.texts.styles["curve names"]:
        ann.set(**scene.texts.styles["curve names"])
    return scene.texts.add("curve names", ann, c), at_left


def stack_at_ends(fig, ends):
    """The names at each end of the screen, [(text, axes, at the left)], stacked in the order of their points: each
    above its point when the point is in the lower half of the frame, below it in the upper half, the stack kept
    inside the frame."""
    groups = {}
    for a, ax, left in ends:
        # Twins share a frame, strips do not.
        groups.setdefault((left, tuple(ax.bbox.extents)), []).append((a, ax))
    for here in groups.values():
        frame = here[0][1].bbox
        middle = (frame.y0 + frame.y1) / 2
        placed = []
        for a, ax in here:
            ax.get_xlim(), ax.get_ylim()
            placed.append((a, ax, 1 if ax.transData.transform(a.xy)[1] < middle else -1))
        stack(fig, placed, frame)


def check_near(fig, ends):
    """PlotFailed when a name at an end stands more than NEAR_HEIGHTS of its height from its curve's point."""
    renderer = fig.canvas.get_renderer()
    for a, ax, _ in ends:
        box, point = text_box(a, renderer), ax.transData.transform(a.xy)[1]
        if max(box.y0 - point, point - box.y1, 0) > NEAR_HEIGHTS * box.height:
            raise PlotFailed(f"curve names: {a.get_text()!r} cannot stand near its curve")


def clear_strip_letters(scene, fig, axes, ends):
    """Keep the default legend in its corner but move it inward past a strip letter when the space is free."""
    main = axes["main"]
    legend = main.get_legend()
    corner = scene.spec.legend.get("loc") if legend is not None else None
    if corner not in CORNERS or fixed_legend(scene) or not any(ax in main.child_axes for _, ax, _ in ends):
        return
    renderer = fig.canvas.get_renderer()
    box = legend.get_window_extent(renderer)
    letters = [text_box(a, renderer) for a, _, _ in ends]
    hits = [b for b in letters if box.overlaps(b)]
    if not hits:
        return
    gap = GAP_PT * fig.dpi / 72
    left = corner.endswith("left")
    dx = max(b.x1 for b in hits) + gap - box.x0 if left else min(b.x0 for b in hits) - gap - box.x1
    moved = box.translated(dx, 0)
    middle = (main.bbox.x0 + main.bbox.x1) / 2
    if (moved.x1 > middle if left else moved.x0 < middle):
        return
    obstacles = letters + [text_box(a, renderer) for group in ("corner texts", "event texts", "other")
                           for a in scene.texts.artists(group) if a.get_visible() and a.get_text()]
    obstacles.extend(ax.get_tightbbox(renderer) for key, ax in axes.items() if not scene.axes_meta[key]["rows"])
    if not any(b is not None and moved.overlaps(b) for b in obstacles):
        legend.set_bbox_to_anchor((dx / main.bbox.width, 0, 1, 1))


def _refit_name(scene, fig, a, frame, line):
    """Retry a vertical overhang on the final axes, preserving the curve and the horizontal anchor."""
    dpi = scene.panels[0].spec.dpi
    box = Bbox.from_extents(*_boxes(fig, dpi, [a])[0])
    if box.x0 < frame.x0 - TOLERANCE_PX or box.x1 > frame.x1 + TOLERANCE_PX:
        return False
    if line is not None:
        # A shorter rise keeps both endpoints of the leader attached.
        dx, dy = a.xyann
        room = (frame.y1 - box.y1 if dy > 0 else box.y0 - frame.y0) * 72 / fig.dpi
        rise = abs(dy) + room - GAP_PT
        if rise >= GAP_PT:
            a.xyann = line.xyann = dx, np.copysign(rise, dy)
            return True
    elif a.get_va() == "bottom":
        # The normal fall-back below the curve is useful only if no other trace is in the way.
        original = a.xy, a.xyann
        c = scene.curves[scene.texts.owner(a)[0]]
        name_above(scene, fig, a.axes, c, a, up=False)
        trial = Bbox.from_extents(*_boxes(fig, dpi, [a])[0])
        if (frame.contains(*trial.p0) and frame.contains(*trial.p1)
                and not any(h.get_path().transformed(h.get_transform()).intersects_bbox(trial, filled=False)
                            for ax in scene.axes.values() for h in ax.lines if h.get_visible())):
            return True
        a.xy, a.xyann = original
        a.set_va("bottom")
    return False


def _anchored(scene, fig, a, line):
    """A frame warning cannot excuse lost text or an ambiguous association with the curve."""
    if line is None:
        if abs(a.xyann[1]) != GAP_PT:
            return False
    elif line.xy != a.xy or line.xyann != a.xyann or not line.get_visible() or not line.arrow_patch.get_visible():
        return False
    old = fig.dpi
    try:
        for dpi in dict.fromkeys((old, scene.panels[0].spec.dpi)):
            fig.set_dpi(dpi)
            renderer = fig.canvas.get_renderer()
            box = a.get_window_extent(renderer)
            point = a.axes.transData.transform(a.xy)
            if (not a.get_visible() or a.get_alpha() == 0 or not is_drawn(box) or not fig.bbox.contains(*box.p0)
                    or not fig.bbox.contains(*box.p1) or not a.axes.bbox.contains(*point)
                    or line is None and not box.containsx(point[0])
                    or line is not None and not is_drawn(line.get_window_extent(renderer))):
                return False
    finally:
        fig.set_dpi(old)
    return True


def check_fit(scene, fig, names, frames, apart=True, leaders=None):
    """Keep the original checks. Only retry framed annotations with a known placement and a warning collector."""
    renderer = fig.canvas.get_renderer()
    boxes = [text_box(a, renderer) for a in names]
    for i, (box, frame) in enumerate(zip(boxes, frames)):
        if (box.x0 < frame.x0 - TOLERANCE_PX or box.x1 > frame.x1 + TOLERANCE_PX
                or box.y0 < frame.y0 - TOLERANCE_PX or box.y1 > frame.y1 + TOLERANCE_PX):
            a = names[i]
            reason = f"curve names: {a.get_text()!r} cannot be placed inside its frame"
            if leaders is None or scene.panels[0].layout_warnings is None:
                raise PlotFailed(reason)
            line = dict(leaders).get(a)
            fitted = _refit_name(scene, fig, a, frame, line)
            if not _anchored(scene, fig, a, line):
                raise PlotFailed(reason)
            boxes[i] = text_box(a, renderer)
            if not fitted:
                layout_issue(scene, "name-frame", reason)
    for i, a in enumerate(boxes if apart else []):
        for b in boxes[i + 1:]:
            if (a.x0 < b.x1 - TOLERANCE_PX and b.x0 < a.x1 - TOLERANCE_PX
                    and a.y0 < b.y1 - TOLERANCE_PX and b.y0 < a.y1 - TOLERANCE_PX):
                raise PlotFailed("curve names: names of different curves cannot be kept apart")


def apply(scene, m):
    n = len(scene.curves)
    name_unnamed(scene)
    place = m.draw("place")
    spec = scene.spec
    if place in IN_LEGEND:
        if spec.legend is None:  # the core's rule: a legend in a corner at random
            corner = str(m.rng.choice(CORNERS))
            m.record("corner", corner)
            spec.legend = {"loc": corner, "fontsize": LEGEND_FONTSIZE}
            spec.corners_taken.add(corner)
            scene.layout.update(legend=True, corner=corner)
        spec.names = "legend"
    else:
        if spec.legend is not None:
            spec.corners_taken.discard(spec.legend.get("loc"))
            spec.legend = None
        scene.layout.update(legend=False, corner="")
        spec.names = "none" if place == "none" else "custom"

    marks, ends, handler = {}, {}, None
    if place == "letters":
        for c in scene.curves:
            marks[c.index], ends[c.index] = letters(c.index).lower(), str(m.rng.choice(("start", "end")))
            m.record("letter", marks[c.index], into=c)
            m.record("end", ends[c.index], into=c)
        handler = LetterHandler(scene, marks)
        spec.legend["handler_map"] = {Line2D: handler}

    def sync(scene):
        for c in scene.curves:
            c.label = c.name if place != "none" else ""
            c.line_kw["label"] = c.name if place in IN_LEGEND else None
        if handler is not None and all(c.name == marks[c.index] for c in scene.curves):
            handler.empty = True  # the names are the letters: each shows once, without a sample
            spec.legend.update(handlelength=0, handletextpad=0)
    scene.on("layout_done", sync)

    at_curves = []  # names drawn at the curves, which must stay inside the frame and apart
    leaders = None

    def frames(scene, names):
        return [scene.axes[scene.curves[scene.texts.owner(a)[0]].axes_name].bbox for a in names]

    if place in ("start", "end", "letters"):
        at_ends = []

        def put(scene, fig, axes):
            for c in scene.curves:
                if c.name and c.handle is not None:
                    ax = axes[c.axes_name]
                    text, at_left = name_at_end(scene, ax, c, marks[c.index] if place == "letters" else c.name,
                                                ends.get(c.index, place))
                    at_ends.append((text, ax, at_left))
                    at_curves.append(text)

        def again(scene, fig, axes):
            stack_at_ends(fig, at_ends)
        scene.on("draw_curves", put)
        scene.on("draw_labels", again)  # the limits are final: tight_layout then sees the names where they stand
        scene.on("draw_final", again)   # the axes moved: stacked again
        scene.on("draw_final", lambda scene, fig, axes: check_near(fig, at_ends))
        if place == "letters":
            scene.on("draw_final", lambda scene, fig, axes: clear_strip_letters(scene, fig, axes, at_ends))
    elif place in ("above", "aside with a line"):
        leaders = []
        ranks = m.rng.permutation(n)
        shares = {c.index: (int(r) + 1) / (n + 1) for c, r in zip(scene.curves, ranks)}
        for c in scene.curves:
            m.record("share", shares[c.index], into=c)
        if place == "aside with a line":
            def put(scene, fig, axes):
                for c in scene.curves:
                    if c.name and c.handle is not None:
                        leaders.append(name_aside(scene, fig, axes[c.axes_name], c, shares[c.index],
                                                  int(ranks[c.index])))
                        at_curves.append(leaders[-1][0])
            scene.on("draw_curves", put)
            scene.on("draw_final", lambda scene, fig, axes: lead(leaders))  # after the core kept the names apart
        else:
            def above_names(scene, fig, axes, preview=False):
                for c in scene.curves:
                    if c.name and c.handle is not None:
                        ax = axes[c.axes_name]
                        create = Annotation if preview else ax.annotate
                        ann = create(c.name, xy=on_line(c, shares[c.index]), xytext=(0, GAP_PT),
                                     textcoords="offset points", ha="center", va="bottom")
                        if preview:
                            ann.set_figure(fig)
                            ann.axes = ax
                        up = name_above(scene, fig, ax, c, ann)
                        if preview:
                            ann.set(**scene.texts.styles["curve names"])
                            yield ann
                        else:
                            yield keep_apart(scene, ann, c, up)

            def put(scene, fig, axes):
                at_curves.extend(above_names(scene, fig, axes))

            # A fragment can test its candidate limits without adding the names a second time.
            scene.texts.preview_names = lambda: list(above_names(scene, scene.axes["main"].figure, scene.axes, True))

            def again(scene, fig, axes):
                # the axes moved in tight_layout: measured again on the same side, then kept apart again by the core
                for ann in at_curves:
                    c = scene.curves[scene.texts.owner(ann)[0]]
                    name_above(scene, fig, axes[c.axes_name], c, ann, up=ann.get_va() == "bottom")
                scene.texts.separate(fig)
            scene.on("draw_labels", put)   # before tight_layout, which then keeps room for them
            scene.on("draw_final", again)
    if place not in ("legend", "none", "outside right"):
        scene.on("draw_final", lambda scene, fig, axes: check_fit(
            scene, fig, at_curves, frames(scene, at_curves), leaders=leaders))

    if place == "outside right":
        right = []

        def put(scene, fig, axes):
            right.extend((name_outside_right(scene, axes[c.axes_name], c), axes[c.axes_name])
                         for c in scene.curves if c.name and c.handle is not None)
            spread(fig, right)
            if right:
                renderer = fig.canvas.get_renderer()
                ax = axes["main"]
                reserved = max(text_box(a, renderer).x1 for a, _ in right) - ax.bbox.x1
                fit_title(scene, fig, ax, reserved)

        def again(scene, fig, axes):
            spread(fig, right)
            names = [a for a, _ in right]
            check_fit(scene, fig, names, [fig.bbox] * len(names))  # inside the figure and apart
            if axes["main"].get_title():
                check_fit(scene, fig, [axes["main"].title], [fig.bbox], apart=False)
        scene.on("draw_labels", put)
        scene.on("draw_final", again)


def warn(settings, cfg):
    """Names at the curve ends in tall stacks cannot all stand near their points: such plots are skipped."""
    curves = cfg.mutators.get("curve-count", {})
    at_ends = [place for place in ("start", "end", "letters") if place in settings["place"]]
    if not curves.get("on") or curves["count"][1] <= MANY_CURVES or not at_ends:
        return []
    lo, hi = curves["count"]
    count = str(lo) if lo == hi else f"{lo} to {hi}"
    return [f"curve-count allows {count} curves. With names at the curve ends ({', '.join(at_ends)}), labels may "
            "stack too high to stay near their points (PlotFailed). Use cfg.check(sample=..., first_seed=...) to "
            "estimate the overall skip rate for these settings."]


MUTATOR = Mutator(
    number=67, _stream_id=98, key="name-place", stage="layout", title="Place of curve names", apply=apply, warn=warn,
    params={"place": Choice(PLACES)},
)
