"""Item 98, name-place: where the curve names show is drawn from a list, one for the plot, a lone curve's too (it is
first given a name in one of the core's formats, Curve 1, Sample A or 1, drawn on this item's stream, unless item 99
names it). The core draws the legend (`spec.names = "legend"`, here always with a legend) and no names (`"none"`); every
other place is drawn here (`"custom"`) as texts of the group "curve names", each registered with its curve. Names are
black, as item 102 leaves them when it is off (the core's own "start" and "end" places draw them in the curve's color).

Names meeting at one end of the curves (start, end, letters) are stacked here in the screen order of their curves'
points, near them, as the names right of the frame are; names above or aside are kept apart by the core once the
layout is final (`scene.texts.separate`, registered as text_at_curve registers its texts; an aside name's line is
drawn on its own, so that only the text is measured). A plot whose names still overlap, leave the frame or stand far
from their points fails with PlotFailed. Names right of
the frame are moved apart here, and the title is wrapped again to fit beside them. The label sync runs at layout_done,
once the names are final (item 99 changes them): `curve.label` is the name wherever it is drawn and "" with "none",
and the legend lists the curves only for the legend and the letters."""
import numpy as np
from matplotlib import rcParams
from matplotlib.font_manager import FontProperties
from matplotlib.legend_handler import HandlerBase, HandlerLine2D
from matplotlib.lines import Line2D
from matplotlib.text import Text

from .. import streams
from ..draw import WRAP_WIDTH, wrap_title
from ..mutator import Mutator
from ..params import Choice
from ..scene import PlotFailed
from ..stages import CORNERS, NAME_FORMATS, curve_names, letters
from ..marks import start_index

PLACES = ("legend", "none", "start", "end", "above", "outside right", "aside with a line", "letters")
IN_LEGEND = ("legend", "letters")
LEGEND_FONTSIZE = 8       # the core's legend
GAP_PT = 4.0              # between a name and its curve, or the frame
ASIDE_PT = (16.0, 28.0)   # a name aside: how far from its point on the curve, along x and along y
STAGGER_PT = 20.0         # names aside: every other pair of neighbours this much further along y
LEADER = {"arrowstyle": "-", "color": "black", "lw": 0.6, "shrinkA": 2, "shrinkB": 0}
TOLERANCE_PX = 0.5        # a name this close to the frame or another name still fits
NEAR_HEIGHTS = 2.0        # a name at an end stands at most this many of its heights from its curve's point
MANY_CURVES = 8           # warn above this many curves with names at the ends: skips measured on 8 plots per count
SKIPS_AT_START = "8 curves 2 of 8 skipped, 10 curves 3 of 8, 12 curves 5 of 8, 15 curves 6 of 8"


def name_unnamed(scene):
    """Curves without a name (a lone curve: the core names only several) get one in a format of the core's rule, drawn
    on a stream of item 98's own (its first spawned child), so that every item that names them names them alike."""
    if all(c.name for c in scene.curves):
        return
    rng = streams.mutator_values(scene.key, 98).spawn(1)[0]
    names = curve_names(NAME_FORMATS[int(rng.integers(len(NAME_FORMATS)))], len(scene.curves))
    for c in scene.curves:
        c.name = c.name or names[c.index]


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


def text_box(artist, renderer):
    """A text's own box on the screen, display pixels, its place brought up to date first (an annotation's text moves
    with its anchor only when it is drawn), without the line of an annotation."""
    if hasattr(artist, "update_positions"):
        artist.update_positions(renderer)
    return Text.get_window_extent(artist, renderer)


def keep_apart(scene, artist, c, up):
    """Register a name of curve c, with the group's style set first so that it is measured as drawn, to be kept apart
    from earlier names by the core once the layout is final, moving up or down (scene.texts.separate)."""
    if scene.texts.styles["curve names"]:
        artist.set(**scene.texts.styles["curve names"])
    scene.texts._apart.append(("curve names", artist, 1 if up else -1))  # what text_at_curve registers
    return scene.texts.add("curve names", artist, c)


def inverted(scene, c, which):
    return c.axes_name == "main" and scene.spec.limits[which].inverted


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
    """Point each name's line at the corner of the name it was drawn from, wherever the name moved."""
    for name, line in pairs:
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
    for left in (True, False):
        here = [(a, ax) for a, ax, at_left in ends if at_left == left]
        if not here:
            continue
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


def cell(scene, fig):
    """Left and right edges, display pixels, of the figure's part this plot is drawn in: the whole figure, or the
    column of its panel."""
    cols = scene.panels[0].grid[1] if len(scene.panels) > 1 else 1
    col = scene.panel % cols
    return fig.bbox.x0 + fig.bbox.width * col / cols, fig.bbox.x0 + fig.bbox.width * (col + 1) / cols


def fit_title(scene, fig, ax, reserved):
    """Wrap the title again (draw.wrap_title) for the axes tight_layout will leave once `reserved` pixels are kept right
    of them: centred on the axes, it must fit within twice the distance from their centre to the nearer edge of the
    figure (of its panel's column), and no wider than the core's wrap."""
    spec, title = scene.spec, ax.title
    if spec.title is None or not title.get_text():
        return
    renderer = fig.canvas.get_renderer()
    lo, hi = cell(scene, fig)
    pad = 1.08 * FontProperties(size=rcParams["font.size"]).get_size_in_points() * fig.dpi / 72  # tight_layout's
    ybox = ax.yaxis.get_tightbbox(renderer)
    left = lo + pad + (max(ax.bbox.x0 - ybox.x0, 0) if ybox is not None else 0)
    centre = (left + hi - pad - reserved) / 2
    width = min(2 * (min(centre - lo, hi - centre) - pad), WRAP_WIDTH * (hi - lo))

    def width_of(text):
        title.set_text(text)
        return title.get_window_extent(renderer).width

    title.set_text(wrap_title(spec.title.text(spec.numbers), width_of, width))
    scene.title_text = title.get_text()


def check_fit(scene, fig, names, frames, apart=True):
    """PlotFailed when a name leaves its frame (frames: one box per name) or, with `apart`, overlaps another name."""
    renderer = fig.canvas.get_renderer()
    boxes = [text_box(a, renderer) for a in names]
    for box, frame in zip(boxes, frames):
        if (box.x0 < frame.x0 - TOLERANCE_PX or box.x1 > frame.x1 + TOLERANCE_PX
                or box.y0 < frame.y0 - TOLERANCE_PX or box.y1 > frame.y1 + TOLERANCE_PX):
            raise PlotFailed(f"curve names: {names[boxes.index(box)].get_text()!r} cannot be placed inside its frame")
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
    elif place in ("above", "aside with a line"):
        ranks = m.rng.permutation(n)
        shares = {c.index: (int(r) + 1) / (n + 1) for c, r in zip(scene.curves, ranks)}
        for c in scene.curves:
            m.record("share", shares[c.index], into=c)
        if place == "aside with a line":
            leaders = []

            def put(scene, fig, axes):
                for c in scene.curves:
                    if c.name and c.handle is not None:
                        leaders.append(name_aside(scene, fig, axes[c.axes_name], c, shares[c.index],
                                                  int(ranks[c.index])))
                        at_curves.append(leaders[-1][0])
            scene.on("draw_curves", put)
            scene.on("draw_final", lambda scene, fig, axes: lead(leaders))  # after the core kept the names apart
        else:
            def put(scene, fig, axes):
                for c in scene.curves:
                    if c.name and c.handle is not None:
                        ax = axes[c.axes_name]
                        ann = ax.annotate(c.name, xy=on_line(c, shares[c.index]), xytext=(0, GAP_PT),
                                          textcoords="offset points", ha="center", va="bottom")
                        at_curves.append(keep_apart(scene, ann, c, name_above(scene, fig, ax, c, ann)))

            def again(scene, fig, axes):
                # the axes moved in tight_layout: measured again on the same side, then kept apart again by the core
                for ann in at_curves:
                    c = scene.curves[scene.texts.owner(ann)[0]]
                    name_above(scene, fig, axes[c.axes_name], c, ann, up=ann.get_va() == "bottom")
                scene.texts.separate(fig)
            scene.on("draw_labels", put)   # before tight_layout, which then keeps room for them
            scene.on("draw_final", again)
    if place not in ("legend", "none", "outside right"):
        scene.on("draw_final", lambda scene, fig, axes: check_fit(scene, fig, at_curves, frames(scene, at_curves)))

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
    return [f"curve-count draws up to {curves['count'][1]} curves: with names at the curve ends "
            f"({', '.join(at_ends)}) plots whose names stack too tall to stand near their points are skipped; "
            f"measured for start: {SKIPS_AT_START}"]


MUTATOR = Mutator(
    number=98, key="name-place", stage="layout", title="Place of curve names", apply=apply, warn=warn,
    params={"place": Choice(PLACES)},
)
