"""The texts of a drawing, by group, and helpers that place texts for draw-stage mutators.

scene.texts holds a style per group, applied by the renderer to every text of the group before tight_layout and again
just before saving. Groups that matplotlib makes (axis labels, tick numbers, title, legend names) are found on every
axes of scene.axes; texts placed with the helpers below are registered in their group, with the curve and the event
they belong to when they belong to one. With no style set nothing is changed, so the base plot keeps its bytes.
"""
import numpy as np

GROUPS = ("axis labels", "tick numbers", "curve names", "event texts", "title", "corner texts", "other")
CORNERS = ("upper left", "upper right", "lower left", "lower right")
LINE_SPACING = 1.25  # stacked texts: lines apart, in font sizes
STACK_GAP_PT = 2.0   # between texts stacked by their measured extent, in points


class Texts:
    def __init__(self, scene):
        self.scene = scene
        self.styles = {g: {} for g in GROUPS}   # Text properties per group: fontfamily, fontsize, fontweight, ...
        self._added = {g: [] for g in GROUPS}   # texts placed while drawing
        self._owners = {}                       # text -> (curve index, event index), None where it has none
        self._stacks = {}                       # how many texts each anchor holds
        self._stacked = {}                      # the texts stacked at an anchor by their extent, in order
        self._apart = []                        # (group, text, +1 up or -1 down): kept off earlier texts of the group
        self._corner_stacks = {}                # (axes, corner) -> its texts from the corner out: kept off legends
        self.corners = {}                       # corners taken on axes other than "main" (main: spec.corners_taken)

    def _check(self, group):
        if group not in GROUPS:
            raise KeyError(f"unknown text group {group!r}; groups are {GROUPS}")

    def style(self, group, **props):
        """Style every text of a group, for example style("tick numbers", fontsize=7, fontweight="bold")."""
        self._check(group)
        self.styles[group].update(props)

    def add(self, group, artist, curve=None, event=None):
        """Register a text drawn by a mutator; it takes its group's style when the styles are applied. curve, event:
        the curve and the event it belongs to (a Curve and an Event, or their indices; a branch has its curve's)."""
        self._check(group)
        self._added[group].append(artist)
        self.own(artist, curve, event)
        return artist

    def own(self, artist, curve=None, event=None):
        """Record the curve and the event a text belongs to, for a text matplotlib made (a legend name)."""
        index = lambda v: getattr(v, "index", v)
        self._owners[artist] = (index(curve), index(event))

    def owner(self, artist):
        """(curve index, event index) of a text, None where it belongs to none."""
        return self._owners.get(artist, (None, None))

    def artists(self, group, curve=None, event=None):
        """The texts of a group on every axes of the drawing, with those registered; with curve (and event), only those
        that belong to it (a Curve and an Event, or their indices)."""
        self._check(group)
        if curve is not None or event is not None:
            want = (getattr(curve, "index", curve), getattr(event, "index", event))
            return [a for a in self.artists(group) if all(w is None or w == o for w, o in zip(want, self.owner(a)))]
        found = []
        for ax in self.scene.axes.values():
            if group == "axis labels":
                found += [ax.xaxis.label, ax.yaxis.label]
            elif group == "tick numbers":
                found += ax.get_xticklabels(which="both") + ax.get_yticklabels(which="both")
                found += [ax.xaxis.get_offset_text(), ax.yaxis.get_offset_text()]
            elif group == "title":
                found.append(ax.title)
            elif group == "curve names" and ax.get_legend() is not None:
                found += ax.get_legend().get_texts()
        return found + self._added[group]

    def apply_styles(self):
        """Set each group's style on its texts. Tick numbers also get their size and color through tick_params, so
        ticks made later keep them."""
        for group, props in self.styles.items():
            if not props:
                continue
            if group == "tick numbers":
                kw = {k: v for k, v in (("labelsize", props.get("fontsize")), ("labelcolor", props.get("color")))
                      if v is not None}
                for ax in self.scene.axes.values():
                    if kw:
                        ax.tick_params(axis="both", which="both", **kw)
            for artist in self.artists(group):
                artist.set(**props)

    def boxes(self, group, fig):
        """[(text, (x0, y0, x1, y1))] in figure fractions, for the texts of a group with something to show. Call it
        from a draw hook, after the texts are placed (draw_final sees them after tight_layout)."""
        renderer = fig.canvas.get_renderer()
        out = []
        for artist in self.artists(group):
            if artist.get_visible() and artist.get_text():
                box = fig.transFigure.inverted().transform(artist.get_window_extent(renderer).get_points())
                out.append((artist, tuple(float(v) for v in box.ravel())))
        return out

    def stacked_height(self, key, fig):
        """Points the texts already stacked at an anchor take upward or downward: their measured heights (rotated
        texts by their rotated box), each with STACK_GAP_PT after it. The text's own box is measured (Text's extent):
        an annotation's extent is empty while its point is outside limits that are not final yet."""
        from matplotlib.text import Text
        renderer = fig.canvas.get_renderer()
        return sum(Text.get_window_extent(a, renderer).height * 72 / fig.dpi + STACK_GAP_PT
                   for a in self._stacked.get(key, []))

    def separate(self, fig):
        """The renderer calls this after tight_layout, when the places on the screen are final. A stack of texts in a
        corner (text_in_corner's) whose box meets a legend's moves out of the corner, down from an upper corner and up
        from a lower one, as a whole, to STACK_GAP_PT past the legend: placed before or after the legend, the texts
        then start beyond it. Each text registered to keep apart (text_at_curve's) moves away from its anchor, up or
        down as it was placed, until its box is at least STACK_GAP_PT from the box of every text of its group placed
        before it, whatever curve that one belongs to."""
        if not self._apart and not self._corner_stacks:
            return
        renderer = fig.canvas.get_renderer()
        gap = STACK_GAP_PT * fig.dpi / 72
        legends = [a.get_legend() for a in self.scene.axes.values() if a.get_legend() is not None]
        legends = [g.get_window_extent(renderer) for g in legends if g.get_visible()]
        for (axes, corner), stack in self._corner_stacks.items():
            down = corner.startswith("upper")
            for _ in range(len(legends) + 1):
                boxes = [a.get_window_extent(renderer) for a in stack if a.get_visible() and a.get_text()]
                hit = [g for g in legends for b in boxes
                       if b.x0 < g.x1 and g.x0 < b.x1 and b.y0 < g.y1 + gap and g.y0 < b.y1 + gap]
                if not hit:
                    break
                shift = (max(b.y1 for b in boxes) - (min(g.y0 for g in hit) - gap) if down
                         else max(g.y1 for g in hit) + gap - min(b.y0 for b in boxes))  # pixels
                for artist in stack:
                    dx, dy = artist.xyann
                    artist.xyann = (dx, dy + (-shift if down else shift) * 72 / fig.dpi)
        for group, artist, sign in self._apart:
            if artist.axes is not None:
                artist.axes.get_xlim()  # the view limits as drawn, before measuring
            placed = self._added[group]
            earlier = [a for a in placed[:placed.index(artist)] if a.get_visible() and a.get_text()]
            for _ in range(len(earlier) + 1):
                box = artist.get_window_extent(renderer)
                hit = [b for b in (a.get_window_extent(renderer) for a in earlier)
                       if box.x0 < b.x1 and b.x0 < box.x1 and box.y0 < b.y1 + gap and b.y0 < box.y1 + gap]
                if not hit:
                    break
                shift = (max(b.y1 for b in hit) + gap - box.y0 if sign > 0
                         else box.y1 - (min(b.y0 for b in hit) - gap))  # pixels
                dx, dy = artist.xyann
                artist.xyann = (dx, dy + sign * shift * 72 / fig.dpi)

    def next_in_stack(self, key):
        """0 for the first text at an anchor, then 1, 2, ...: how many lines to move a new text off its anchor."""
        k = self._stacks.get(key, 0)
        self._stacks[key] = k + 1
        return k


def _line_height(kw):
    size = kw.get("fontsize", kw.get("size"))
    if size is None:
        import matplotlib
        size = matplotlib.rcParams["font.size"]
    return float(size) * LINE_SPACING


def taken_corners(scene, axes="main"):
    """The set of corners of an axes that hold a text block: the legend's and the corner texts'."""
    return scene.spec.corners_taken if axes == "main" else scene.texts.corners.setdefault(axes, set())


def free_corner(scene, rng, axes="main"):
    """A corner of the axes not taken by another text block (legend, corner texts), at random; if every corner is
    taken, any corner at random. rng: the mutator's stream."""
    free = [c for c in CORNERS if c not in taken_corners(scene, axes)]
    return str(rng.choice(free or list(CORNERS)))


def text_in_corner(scene, text, corner, axes="main", group="corner texts", pad=0.02, curve=None, event=None, **kw):
    """A text in a corner of the axes, inside it, stacked under (upper corners) or over (lower corners) the texts
    already put there; the corner is marked taken. Once the layout is final the corner's stack moves past a legend
    in that corner (Texts.separate). curve, event: what it belongs to, if anything. Other keywords go to matplotlib's
    annotate."""
    if corner not in CORNERS:
        raise ValueError(f"unknown corner {corner!r}; corners are {CORNERS}")
    ax = scene.axes[axes]
    upper, left = corner.startswith("upper"), corner.endswith("left")
    k = scene.texts.next_in_stack(("corner", axes, corner))
    offset = -k * _line_height(kw) if upper else k * _line_height(kw)
    artist = ax.annotate(text, xy=(pad if left else 1 - pad, 1 - pad if upper else pad), xycoords="axes fraction",
                         xytext=(0, offset), textcoords="offset points", ha="left" if left else "right",
                         va="top" if upper else "bottom", **kw)
    taken_corners(scene, axes).add(corner)
    scene.texts._corner_stacks.setdefault((axes, corner), []).append(artist)
    return scene.texts.add(group, artist, curve, event)


def event_side(scene, curve, event):
    """Where an event faces in plot units: a peak "up" or "down" (the way its top points from the curve without it);
    a step "up" when the curve falls across it in plot units (the open side is above, after the step), else "down"."""
    from .draw import event_plot_points
    if not event.is_step:
        points = event_plot_points(scene, curve, event)
        return "up" if points["peak"][1] >= points["onset"][1] else "down"
    T = np.array([event.truth["tg_C"] + 3 * event.p["width_K"]])  # after the step: its whole size
    with_it = curve.y_map(curve.baseline_at(T) + event.profile(T))
    return "up" if (with_it - curve.y_map(curve.baseline_at(T)))[0] < 0 else "down"


def text_beside_event(scene, curve, event, text, gap_pt=4.0, group="event texts", **kw):
    """A text beside a drawn event, on the side it faces (event_side): above or below a peak's top, centered; beside a
    step's Tg point, after it, above when the curve falls and below when it rises. The sides are those on the screen:
    with an inverted y axis (spec.limits) above and below swap, with an inverted x axis "after" is to the left.
    Several texts at one event stack outward, each beyond the measured box of those before it (a vertical text by its
    length); the group's style is set on the text first, so it is measured as drawn. Other keywords go to matplotlib's
    annotate."""
    from .draw import event_plot_points
    ax = scene.axes[curve.axes_name]
    points = event_plot_points(scene, curve, event)
    up = (event_side(scene, curve, event) == "up") != _inverted(scene, curve.axes_name, "y")  # on the screen
    key = ("event", curve.index, event.index)
    scene.texts.next_in_stack(key)
    dy = (gap_pt + scene.texts.stacked_height(key, ax.figure)) * (1 if up else -1)
    if event.is_step:
        left = _inverted(scene, curve.axes_name, "x")  # after the step is to the left on the screen
        xy, dx, ha = points["tg"], -gap_pt if left else gap_pt, "right" if left else "left"
    else:
        xy, dx, ha = points["peak"], 0.0, "center"
    artist = ax.annotate(text, xy=xy, xycoords="data", xytext=(dx, dy), textcoords="offset points", ha=ha,
                         va="bottom" if up else "top", **kw)
    if scene.texts.styles[group]:
        artist.set(**scene.texts.styles[group])
    scene.texts._stacked.setdefault(key, []).append(artist)
    return scene.texts.add(group, artist, curve, event)


def _inverted(scene, axes, which):
    """Whether an axis will run the other way: set for the main axes in spec.limits, applied after the texts."""
    return axes == "main" and scene.spec.limits[which].inverted


def text_at_curve(scene, curve, text, end="start", gap_pt=4.0, group="curve names", **kw):
    """A text at a curve's start or end of recording (start: the left end on heating, the right end on cooling),
    inside the frame: it starts at the end's x and runs inward, above the end when the end is in the lower half of
    the drawn data and below it when in the upper half. Several texts at one end stack away from it by their measured
    boxes; once the layout is final (Texts.separate) a text also moves on past texts of its group placed before it at
    other curves' ends, so names of curves ending close together do not overlap. Other keywords go to matplotlib's
    annotate."""
    from .marks import start_index
    if end not in ("start", "end"):
        raise ValueError(f"end is 'start' or 'end', not {end!r}")
    i = start_index(curve.x, curve.direction)
    if end == "end":
        i = len(curve.x) - 1 - i
    y = curve.y if np.isfinite(curve.y[i]) else curve.y_clean
    ax = scene.axes[curve.axes_name]
    at_left = (i == 0) != _inverted(scene, curve.axes_name, "x")
    lo, hi = ax.dataLim.intervaly
    upper = (y[i] - lo > (hi - lo) / 2) != _inverted(scene, curve.axes_name, "y")  # on the screen
    key = ("curve", curve.index, end)
    scene.texts.next_in_stack(key)
    dy = (gap_pt + scene.texts.stacked_height(key, ax.figure)) * (-1 if upper else 1)
    artist = ax.annotate(text, xy=(curve.x[i], y[i]), xycoords="data", xytext=(0.0, dy), textcoords="offset points",
                         ha="left" if at_left else "right", va="top" if upper else "bottom", **kw)
    if scene.texts.styles[group]:
        artist.set(**scene.texts.styles[group])
    scene.texts._stacked.setdefault(key, []).append(artist)
    scene.texts._apart.append((group, artist, -1 if upper else 1))
    return scene.texts.add(group, artist, curve)
