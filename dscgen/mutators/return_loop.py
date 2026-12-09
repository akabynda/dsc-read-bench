"""Item 37, return-loop: each curve, having reached the end of its recording, is recorded back the other way as a second
line of the curve (curve.add_branch): the same color, background and events, its own noise of the same size. The
cooling line lies on the exo side, its events facing exo; the heating line lies on the endo side, its events facing endo
(so on a heating curve every peak becomes a melting). The return line's peaks are mirrored about their tops, and its
events are shifted along its run, one after another from the edge it runs to, each by a share Δ of its free path: from
its reach on that side to the next obstacle, the window's edge less the core's margin or the event already shifted
ahead of it, so they keep their order and stay whole. So that a mirrored peak fits where its original was placed, each
peak's reach is the larger of its two sides on both (set at event_drawn, after every other item of the events stage:
this item runs last there, after item 36). The lines are a gap Φ·h apart (h: the curve's highest event) and meet
smoothly where the recording turns, over a length L·W (W: the window's width), and also at the loop's start if it is
closed. Each line's direction is marked as item 116 marks it when that item is applied, or else by its word near its
start, outside the loop where there is room. Φ, Δ, L and the start are drawn once per plot. The core takes the right
answers of each line in its own direction (on cooling the onset is on the hot edge)."""
import numpy as np

from ..marks import start_index
from ..mutator import Mutator
from ..params import Choice, FloatRange
from ..scene import Event

OTHER = {"heating": "cooling", "cooling": "heating"}
STARTS = ("closed", "open")
MARKS_KEY = "direction-arrow"  # item 116: marks the direction of every line when applied
MARKED_BY = "cooling"          # item 36 records the curves it marked itself (info["cooling"]["mark"])
WORD_GAP_PT = 3.0              # between a direction word and the line under or over it


def converge(u):
    """0 where the lines meet (u = 0), rising to 1 at u = 1 and staying there: 1 − (1 − u)⁴, steep at the meeting
    point, as the signal swings after the turn, and level where it joins the line."""
    u = np.clip(u, 0.0, 1.0)
    return 1 - (1 - u) ** 4


class Level:
    """A baseline part: a constant, W/g."""

    def __init__(self, value):
        self.value = value

    def __call__(self, T):
        return np.full(np.shape(T), self.value, float)


class Meet:
    """A baseline part of the return line that brings it onto its curve at `edge`: (1 − converge(|T − edge| / length))
    · gap, where gap is the curve's noise-free value at the edge less the return line's without this part."""

    def __init__(self, edge, length, gap):
        self.edge, self.length, self.gap = float(edge), float(length), float(gap)

    def __call__(self, T):
        return (1 - converge(np.abs(np.asarray(T, float) - self.edge) / self.length)) * self.gap


def noise_free(line, T):
    events = line.events_at(T)
    return line.baseline_at(T) + (0.0 if events is None else events)


def reserve_mirror(scene, curve, ev, j):
    """A peak's reach becomes the larger of its two sides on both, so that placement leaves room for it mirrored."""
    if ev.is_step:
        return
    old = ev.reach
    ev.reach = lambda span, level: (max(old(span, level)),) * 2


def back_reach(orig, span, level):
    """The reach of the original event on the return line: a peak's sides swapped (mirrored), a step's as they are."""
    left, right = orig.reach(span, level)
    return (left, right) if orig.is_step else (right, left)


def back_events(scene, curve, direction, delta):
    """The curve's drawn events as the return line recorded in `direction` meets them, from the left, and their shifts,
    K. The line runs to the cold edge on cooling and to the hot one on heating; its events are shifted one after
    another from that edge, each by `delta` of its free path: from its reach on that side to the next obstacle, the
    window's edge less the core's margin, or the event shifted before it (none if it already reaches past it). So they
    keep their order and stay whole. A peak is mirrored about its top; every event faces exo on cooling and endo on
    heating. Its shape reads the original's profile when it is computed, so changes of the original's shape by other
    items are kept; its reach is the original's, mirrored for a peak."""
    w, rules = scene.window, scene.rules
    span, level = w.width, rules.reach_level
    cooling = direction == "cooling"
    originals = sorted(curve.drawn_events, key=lambda ev: ev.center, reverse=not cooling)  # from the edge run to
    obstacle = w.start + rules.margin_K if cooling else w.start + w.width - rules.margin_K
    made = []
    for orig in originals:
        left, right = back_reach(orig, span, level)
        if cooling:
            shift = -delta * max(orig.center - left - obstacle, 0.0)
            obstacle = orig.center + shift + right
        else:
            shift = delta * max(obstacle - orig.center - right, 0.0)
            obstacle = orig.center + shift - left
        made.append((back_event(orig, direction, shift), shift))
    return sorted(made, key=lambda pair: pair[0].center)


def back_event(orig, direction, shift):
    """The event `orig` moved by `shift` K, a peak mirrored about its top, facing exo on cooling and endo on heating."""
    kind = "glass_transition" if orig.is_step else ("crystallization" if direction == "cooling" else "melting")
    ev = Event(dict(orig.p, event_C=orig.center + shift, event=kind))
    ev.sign = 1 if direction == "cooling" else -1
    if orig.is_step:  # orig.sign · orig.profile is the original's size, ≥ 0: height · shape
        ev.shape = lambda T, e: orig.sign * orig.profile(orig.center + (T - e.center)) / e.height
    else:
        ev.shape = lambda T, e: orig.sign * orig.profile(orig.center - (T - e.center)) / e.height
    ev.reach = lambda span, level: back_reach(orig, span, level)
    return ev


SLIDE = np.linspace(0, 0.45, 16)  # where a word may stand, as shares of its line's points from the start


def place_word(scene, fig, ax, line, other, word):
    """The word at the line's start (the left end on heating, the right end on cooling), beyond the line's farthest
    point under the word, on the side away from the other line of the loop. When there it would leave the axes, it
    stands on the other side if it clears the other line there; else it moves along the line from the start, by up to
    0.45 of its points, to the first place where, on either side, it stays inside the axes and clears the other line;
    if there is none, at the start on the far side. Registered in the group "other" with its curve; returns it and
    whether it stands above."""
    renderer = fig.canvas.get_renderer()
    ax.get_xlim(), ax.get_ylim()  # autoscale now: transData uses stale limits until they are read

    def screen(l):
        xy = np.column_stack([np.concatenate([l.x, l.x]), np.concatenate([l.y, l.y_clean])])
        return ax.transData.transform(xy[np.isfinite(xy[:, 1])])

    own, theirs = screen(line), screen(other)
    outward = bool(np.mean(own[:, 1]) > np.mean(theirs[:, 1]))  # up on the screen: away from the other line
    first = start_index(line.x, line.direction)
    inward = 1 if first == 0 else -1
    gap = WORD_GAP_PT * fig.dpi / 72
    box_ax = ax.get_window_extent(renderer)
    artist = ax.annotate(word, xy=(line.x[first], line.y_clean[first]), xycoords="data", xytext=(0, 0),
                         textcoords="offset points", ha="left" if line.direction == "heating" else "right",
                         color=line.color)
    if scene.texts.styles["other"]:
        artist.set(**scene.texts.styles["other"])

    def put(i, up):
        """Stand the word at point i, beyond the line's farthest point under it; True if it stays inside the axes and
        clears the other line."""
        artist.set_va("bottom" if up else "top")
        artist.xyann = (0, WORD_GAP_PT if up else -WORD_GAP_PT)
        artist.xy = (line.x[i], line.y_clean[i])
        box = artist.get_window_extent(renderer)
        under = own[(own[:, 0] >= box.x0) & (own[:, 0] <= box.x1)]
        if len(under):
            k = np.argmax(under[:, 1]) if up else np.argmin(under[:, 1])
            artist.xy = (line.x[i], ax.transData.inverted().transform(under[k])[1])  # the same place along the line
            box = artist.get_window_extent(renderer)
        hit = ((theirs[:, 0] >= box.x0 - gap) & (theirs[:, 0] <= box.x1 + gap) & (theirs[:, 1] >= box.y0 - gap)
               & (theirs[:, 1] <= box.y1 + gap))
        return box.y0 >= box_ax.y0 and box.y1 <= box_ax.y1 and not hit.any()

    n = len(line.x)
    tries = [(first, outward), (first, not outward)]
    tries += [(first + inward * int(share * (n - 1)), up) for share in SLIDE[1:] for up in (outward, not outward)]
    for i, up in tries:
        if put(i, up):
            break
    else:
        i, up = tries[0]
        put(i, up)
    return scene.texts.add("other", artist, curve=line.index), up


def keep_apart(fig, placed):
    """Once the layout is final: each word (artist, up) placed after others moves on the way it was placed, up or
    down, until its box is WORD_GAP_PT from the boxes of the words before it (the starts of loops drawn close together
    put them at one place)."""
    renderer = fig.canvas.get_renderer()
    gap = WORD_GAP_PT * fig.dpi / 72
    for k, (artist, up) in enumerate(placed):
        earlier = [a for a, _ in placed[:k]]
        for _ in range(k + 1):
            box = artist.get_window_extent(renderer)
            hit = [b for b in (a.get_window_extent(renderer) for a in earlier)
                   if box.x0 < b.x1 and b.x0 < box.x1 and box.y0 < b.y1 + gap and b.y0 < box.y1 + gap]
            if not hit:
                break
            shift = max(b.y1 for b in hit) + gap - box.y0 if up else box.y1 - (min(b.y0 for b in hit) - gap)
            dx, dy = artist.xyann
            artist.xyann = (dx, dy + (shift if up else -shift) * 72 / fig.dpi)


SHAPE_KEYS = ("peak-skew", "peak-foot-left")  # items 11 and 12: peaks with one long side


def warn(settings, cfg):
    """The room reserved for mirroring costs most with lopsided peaks and many events per curve."""
    count = cfg.mutators.get("event-number", {})
    shapes = [key for key in SHAPE_KEYS if cfg.mutators.get(key, {}).get("on")]
    if not shapes or not count.get("on") or count["count"][1] < 4:
        return []
    return [f"{' and '.join(shapes)} with up to {count['count'][1]} events per curve (event-number): each peak is "
            "placed with its longer side on both, for its mirror on the return line, so peaks come out narrower and "
            "plots slower (measured with 5 events and items 9, 11 and 12: peaks 22 % narrower, 0.27 to 0.52 s a plot "
            "on average, at most 2.6 s; with all 75 mutators at most 12 s)"]


def apply(scene, m):
    gap, delta, length, start = m.draw("gap"), m.draw("shift"), m.draw("length"), m.draw("start")
    mine = {}  # id -> return line

    def add(scene):
        for c in scene.curves:
            if c.direction == "heating":  # on heating every event faces endo
                for ev in c.events:
                    if not ev.is_step and ev.sign > 0:
                        ev.sign, ev.p["event"] = -1, "melting"
                        m.record("turned", "crystallization", into=ev)
            events = []
            for ev, shift in back_events(scene, c, OTHER[c.direction], delta):
                m.record("shift_K", shift, into=ev)
                events.append(ev)
            b = c.add_branch(OTHER[c.direction], events)
            mine[id(b)] = b

    def prepared(scene, b):
        if id(b) not in mine:
            return
        c = b.parent
        b.baseline_parts.append(Level((1 if b.direction == "cooling" else -1) * gap * c.highest.height))
        turn, first = (c.T[-1], c.T[0]) if c.direction == "heating" else (c.T[0], c.T[-1])
        edges = [turn] + ([first] if start == "closed" else [])
        at = np.array(edges, float)
        gaps = noise_free(c, at) - noise_free(b, at)  # each meeting part is 0 at the other edge: L·W < W/2
        for edge, g in zip(edges, gaps):
            b.baseline_parts.append(Meet(edge, length * scene.window.width, g))

    def mark(scene, fig, axes):
        marks = scene.runs.get(MARKS_KEY)
        if marks is not None and marks.applied:
            return
        placed = []
        for c in scene.curves:
            for b in c.branches:
                if id(b) not in mine or c.handle is None or b.handle is None:
                    continue
                for line, other in ((c, b), (b, c)):
                    if line is c and "mark" in c.info.get(MARKED_BY, {}):
                        continue  # item 36 marked the curve already
                    placed.append(place_word(scene, fig, axes[line.axes_name], line, other, line.direction))
                    m.record("mark", "word", into=line)
        scene.on("draw_final", lambda scene, fig, axes: keep_apart(fig, placed))

    scene.on("event_drawn", reserve_mirror)
    scene.on("events_placed", add)
    scene.on("curve_prepared", prepared)
    # the marks are registered once every mutator of the events stage has run, so that they come after item 36's
    scene.on("layout_done", lambda scene: scene.on("draw_labels", mark))


MUTATOR = Mutator(
    number=37, key="return-loop", stage="events", title="Return loop", apply=apply, warn=warn,
    order=float("inf"),  # last in the events stage, after item 36: the reach it sets is that of the final shapes
    params={"gap": FloatRange(lo=0, lo_open=True),
            "shift": FloatRange(lo=0, hi=1, hi_open=True),
            "length": FloatRange(lo=0, hi=0.5, lo_open=True, hi_open=True),
            "start": Choice(STARTS)},
)
