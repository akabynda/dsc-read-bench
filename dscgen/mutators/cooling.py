"""Item 27, cooling: each curve is recorded on heating or on cooling, one direction for all curves or one per curve.
On a cooling curve every peak is a crystallization: its whole heating profile, wrappers included, mirrored about its
top and pointing up, exo; every step stays in its place and goes the other way. Shapes of other items are in the
heating frame: this mutator runs last in the events stage, so its event_drawn callback mirrors them after theirs, and
peaks are renamed crystallization only once the events are placed, so redraws keep their heating type. The core takes
the truth in the order of recording (onset on the hot edge, decisions.md point 10) and writes the direction into the
title. When the title does not name the direction or the curves were recorded in different directions, each curve is
marked by the word at its start, normally above the line under it, fitted inside the final frame unless its line
already has a direction mark. Curves with
branches are left to the item that makes the loop, which marks both lines."""
import numpy as np
from matplotlib.transforms import ScaledTranslation

from ..marks import _under_word, mark_direction, register_direction_mark
from ..mutator import Mutator
from ..params import Choice
from ..scene import PlotFailed
from ..texts import text_box

DIRECTIONS = ("heating", "cooling")
SCOPES = ("one for all", "per curve")


def swap(reach):
    return reach[1], reach[0]


def to_cooling(scene, curve, ev, j):
    """The event as recorded on cooling, from its heating-frame profile. Without wrappers the shape is mirrored (a
    peak, its reach's sides swapped) or the sign turned (a step); with wrappers the whole heating profile becomes the
    shape, mirrored for a peak, and its reach is measured."""
    if curve.direction != "cooling":
        return
    if not ev.wrappers:
        if ev.is_step:
            ev.sign = -ev.sign
        else:
            old = ev.shape
            ev.wrap_shape(lambda T, e: old(2 * e.center - T, e), swap)
            ev.sign = 1
        return
    shape, wrappers, sign = ev.shape, list(ev.wrappers), ev.sign

    def heating(T, e):
        y = (sign * e.height) * shape(T, e)
        for wrap in wrappers:
            y = wrap(T, y, e)
        return y

    ev.wrappers = []
    if ev.is_step:  # profile = -sign · h · heating / (sign · h) = -heating
        ev.wrap_shape(lambda T, e: heating(T, e) / (sign * e.height))
        ev.sign = -sign
    else:           # profile = h · heating(2c - T) / (sign · h): pointing up
        ev.wrap_shape(lambda T, e: heating(2 * e.center - T, e) / (sign * e.height))
        ev.sign = 1


def rename_peaks(scene):
    for c in scene.curves:
        if c.direction == "cooling":
            for ev in c.events:
                if not ev.is_step:
                    ev.p["event"] = "crystallization"


def needs_marks(scene):
    """True when the title does not name the direction of the curves or they were recorded in different directions."""
    directions = {c.direction for c in scene.curves}
    return len(directions) > 1 or directions.pop() not in (scene.title_text or "").lower()


def mark_word(fig, ax, c):
    """The direction word at the start of the curve's line, then raised so it stands above the highest point of the
    line under it (mark_direction puts it above the start point, which noise may leave below its neighbours)."""
    word = mark_direction(ax, c.x, c.y, c.direction, kind="word", color=c.color)
    ax.get_xlim(), ax.get_ylim()  # autoscale now: transData uses stale limits until they are read
    box = word.get_window_extent(fig.canvas.get_renderer())
    x0, x1 = sorted(ax.transData.inverted().transform([[box.x0, box.y0], [box.x1, box.y0]])[:, 0])
    under = (c.x >= x0) & (c.x <= x1) & np.isfinite(c.y)
    if under.any():
        screen_y = ax.transData.transform(np.column_stack([c.x[under], c.y[under]]))[:, 1]
        x, y = word.get_position()
        top = c.y[under][np.argmax(screen_y)]
        if ax.transData.transform((x, top))[1] > ax.transData.transform((x, y))[1]:
            word.set_position((x, top))
    return word


def fit_words(fig, words):
    """Keep valid start words unchanged; fit overflowing words above or below their line in the final frame.
    A word may move inward by one word-width to clear a legend, but never changes the curve or axes limits."""
    renderer = fig.canvas.get_renderer()
    gap = 6 * fig.dpi / 72
    for c, word in words:
        ax = word.axes
        frame = ax.get_window_extent(renderer)
        box = text_box(word, renderer)
        path = c.handle.get_transform().transform_path(c.handle.get_path())
        stroke = c.handle.get_linewidth() * fig.dpi / 144

        def fits(b):
            return frame.x0 <= b.x0 and b.x1 <= frame.x1 and frame.y0 <= b.y0 and b.y1 <= frame.y1

        if fits(box) and not path.intersects_bbox(box.padded(stroke), filled=False):
            continue
        transform = word.get_transform()
        inward = 1 if ax.transData.transform((c.x[-1], 0))[0] > ax.transData.transform((c.x[0], 0))[0] else -1
        if c.direction == "cooling":
            inward = -inward
        legend = ax.get_legend()
        obstacles = [legend.get_window_extent(renderer)] if legend is not None and legend.get_visible() else []
        obstacles += [text_box(other, renderer) for _, other in words if other is not word and other.axes is ax]
        paths = [(line.get_transform().transform_path(line.get_path()), line.get_linewidth() * fig.dpi / 144)
                 for line in ax.lines if line.get_visible()]
        placed = False
        for slide in np.linspace(0, box.width, 9):
            dx = float(np.clip(inward * slide, frame.x0 - box.x0, frame.x1 - box.x1))
            under = _under_word(path, box.x0 + dx - stroke, box.x1 + dx + stroke)
            if not under.size:
                continue
            shifts = [under.max() + gap + stroke - box.y0, under.min() - gap - stroke - box.y1]
            # A legend can cover the start: also try just beyond its vertical edges.
            if legend is not None and legend.get_visible():
                bounds = legend.get_window_extent(renderer)
                shifts += [bounds.y0 - gap - box.y1, bounds.y1 + gap - box.y0]
            for dy in shifts:
                candidate = box.translated(dx, dy)
                if not fits(candidate) or any(candidate.overlaps(b) for b in obstacles):
                    continue
                if any(p.intersects_bbox(candidate.padded(s), filled=False) for p, s in paths):
                    continue
                word.set_transform(transform + ScaledTranslation(dx / fig.dpi, dy / fig.dpi, fig.dpi_scale_trans))
                placed = True
                break
            if placed:
                break
        if not placed:
            raise PlotFailed("a cooling direction word cannot fit near its line's start inside the final frame")


def apply(scene, m):
    if m.draw("scope") == "one for all":
        direction = m.draw("direction")
        for c in scene.curves:
            c.direction = direction
    else:
        for c in scene.curves:
            c.direction = m.draw("direction")

    words = []

    def mark(scene, fig, axes):
        if needs_marks(scene):
            for c in scene.curves:
                if c.handle is not None and not c.branches and not c.direction_marks:
                    word = register_direction_mark(scene, c, mark_word(fig, axes[c.axes_name], c))
                    words.append((c, word))
                    m.record("mark", "word", into=c)

    scene.on("event_drawn", to_cooling)
    scene.on("events_placed", rename_peaks)
    scene.on("draw_labels", mark)
    scene.on("draw_final", lambda scene, fig, axes: fit_words(fig, words))


MUTATOR = Mutator(
    number=27, _stream_id=36, key="cooling", stage="events", title="Direction of recording", apply=apply,
    order=float("inf"),  # last in the events stage, so it mirrors the shapes of the other mutators after them
    params={"direction": Choice(DIRECTIONS), "scope": Choice(SCOPES)},
)
