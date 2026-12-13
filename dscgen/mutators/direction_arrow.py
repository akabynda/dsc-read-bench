"""Item 84, direction-arrow: every curve, and every branch of a curve recorded there and back (curve.add_branch), is
marked with the way it was recorded: a word at its start (text_at_curve), an arrow beside it (marks.mark_direction,
above the highest point of the line under the arrow), an arrowhead on the line itself, or the word and an arrow beside.
The word is one of the heating words or one of the cooling words, each spelling drawn once for the plot. An arrow
stands at a random place of its line and points the way the temperature went: to higher temperatures on heating, to
lower on cooling. Marks take the colour of their line. The core records every mark per line, so items 27 and 28 add
no words of their own to a line marked here; lines already marked by another drawing hook are left as they are."""
import numpy as np

from ..marks import mark_direction, place_direction_words, register_direction_mark
from ..mutator import Mutator
from ..params import Choice
from ..texts import _inverted, text_at_curve

KINDS = ("word", "arrow beside", "head on curve", "word and arrow beside")
AT = (0.05, 0.95)     # an arrow's place: a share of its line's points, drawn uniformly
ARROW_SHARE = 0.06    # an arrow beside the line: its length, share of the line's x span (mark_direction's)
HEAD_SHARE = 0.015    # an arrowhead on the line: from its base to its tip, share of the line's x span
HEAD_SIZE = 20        # mutation scale of the arrowhead, points: 8 points long


def drawn_lines(scene):
    """Every curve and branch drawn on the plot."""
    return [line for c in scene.curves for line in c.lines if line.handle is not None]


def arrow_beside(scene, ax, line, at):
    """mark_direction's arrow, above the highest point (on the screen) of the line under it."""
    x, y = line.x, line.y if np.isfinite(line.y).any() else line.y_clean
    i = int(round(at * (len(x) - 1)))
    half = ARROW_SHARE * (x[-1] - x[0]) / 2
    under = (np.abs(x - x[i]) <= half) & np.isfinite(y)
    inverted = _inverted(scene, line.axes_name, "y")  # above on the screen is the lowest printed value when inverted
    lifted = y.astype(float)
    if under.any():
        lifted[i] = np.min(y[under]) if inverted else np.max(y[under])
    return mark_direction(ax, x, lifted, line.direction, kind="arrow", at=at, length=ARROW_SHARE, color=line.color)


def head_on_curve(ax, line, at):
    """An arrowhead on the noise-free line at the share `at` of its points, pointing the way of recording along it."""
    x, y = line.x, line.y_clean
    i = int(round(at * (len(x) - 1)))
    k = max(1, int(round(HEAD_SHARE * (len(x) - 1))))
    j = max(i - k, 0) if line.direction == "heating" else min(i + k, len(x) - 1)  # behind the tip
    props = {"arrowstyle": "-|>", "color": line.color, "lw": line.handle.get_linewidth(), "shrinkA": 0, "shrinkB": 0,
             "mutation_scale": HEAD_SIZE}
    return ax.annotate("", xy=(x[i], y[i]), xytext=(x[j], y[j]), xycoords="data", textcoords="data", arrowprops=props)


def apply(scene, m):
    kind = m.draw("kind")
    words = {"heating": m.draw("heating"), "cooling": m.draw("cooling")}
    placed_words = []

    def place(scene, fig, axes):
        for line in drawn_lines(scene):
            if line.direction_marks:
                continue
            ax = axes[line.axes_name]
            if kind in ("word", "word and arrow beside"):
                word = words[line.direction]
                artist = text_at_curve(scene, line, word, "start", group="other", color=line.color)
                placed_words.append((line, artist))
                register_direction_mark(scene, line, artist)
                m.record("word", word, into=line)
            if kind != "word":
                at = float(m.rng.uniform(*AT))
                if kind == "head on curve":
                    artist = head_on_curve(ax, line, at)
                else:
                    artist = arrow_beside(scene, ax, line, at)
                register_direction_mark(scene, line, artist)
                m.record("arrow_at", at, into=line)
    scene.on("draw_curves", place)
    scene.on("draw_labels", lambda scene, fig, axes: scene.on(
        "draw_final", lambda scene, fig, axes: place_direction_words(scene, fig, placed_words)))


MUTATOR = Mutator(
    number=84, _stream_id=116, key="direction-arrow", stage="draw", title="Mark of the direction of recording",
    apply=apply,
    params={"kind": Choice(KINDS), "heating": Choice(("heating", "Heating", "2nd heating")),
            "cooling": Choice(("cooling", "Cooling"))},
)
