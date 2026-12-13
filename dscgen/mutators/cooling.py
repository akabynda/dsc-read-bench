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

from ..direction_layout import fit_words
from ..marks import mark_direction, register_direction_mark
from ..mutator import Mutator
from ..params import Choice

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
        scene.on("draw_final", lambda scene, fig, axes: fit_words(scene, fig, words, gap_pt=6))

    scene.on("event_drawn", to_cooling)
    scene.on("events_placed", rename_peaks)
    scene.on("draw_labels", mark)


MUTATOR = Mutator(
    number=27, _stream_id=36, key="cooling", stage="events", title="Direction of recording", apply=apply,
    order=float("inf"),  # last in the events stage, so it mirrors the shapes of the other mutators after them
    params={"direction": Choice(DIRECTIONS), "scope": Choice(SCOPES)},
)
