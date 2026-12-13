"""Item 44, axis-text-color: on every axes of the drawing, the label, the numbers, or the label and the numbers of its
vertical axis are printed in the color of a random curve drawn on that axes. The choice of what is colored and the
curve are drawn for each axes that shows a label or numbers. An axes with no curve of its own whose box holds axes with
curves (the frame round strips, which holds the one label of the vertical axis) takes a random curve of those; an axes
with neither takes the color of a random line drawn on it (a line that is not a curve, such as a copy in an inset); an
axes with no line keeps its texts. Only what is shown is colored and recorded: an empty or hidden label, or numbers
not shown, are left alone. Applied at draw_final, when every axes and its texts are made; the numbers' color is set
through tick_params, so ticks made later keep it, and the offset text ("1e3") takes it too."""
import numpy as np
from matplotlib.colors import to_hex

from ..mutator import Mutator
from ..params import Choice

WHAT = ("label", "numbers", "label and numbers")


def line_colors(scene, names, curves_only):
    """{curve index: color} of the curves drawn on the axes `names`, in the order of spec.lines; with curves_only
    False, {("line", k): color} of the lines that are not curves."""
    out = {}
    for k, (line, handle) in enumerate(zip(scene.spec.lines, scene.line_handles)):
        if line.axes not in names or (line.curve is None) == curves_only:
            continue
        out.setdefault(line.curve if curves_only else ("line", k), to_hex(handle.get_color()))
    return out


def inside(ax, other):
    """Whether the box of `other` lies in the box of `ax` (figure fractions)."""
    (x0, y0), (x1, y1) = ax.get_position().get_points()
    (u0, v0), (u1, v1) = other.get_position().get_points()
    tol = 1e-9
    return x0 - tol <= u0 and u1 <= x1 + tol and y0 - tol <= v0 and v1 <= y1 + tol


def colors_for(scene, axes, name):
    """The colors an axes' texts may take: its curves', else those of the curves on axes inside its box, else its
    other lines'."""
    found = line_colors(scene, {name}, True)
    if not found:
        held = {other for other, a in axes.items() if other != name and inside(axes[name], a)}
        found = line_colors(scene, held, True)
    return found or line_colors(scene, {name}, False)


def shown(ax):
    """(label shown, numbers shown) of the vertical axis."""
    if not ax.get_visible() or not ax.yaxis.get_visible():
        return False, False
    label = ax.yaxis.label
    numbers = [t for t in ax.get_yticklabels() if t.get_visible() and t.get_text()]
    offset = ax.yaxis.get_offset_text()
    return bool(label.get_visible() and label.get_text()), bool(numbers or (offset.get_visible() and offset.get_text()))


def apply(scene, m):
    def color(scene, fig, axes):
        for name, ax in axes.items():
            label, numbers = shown(ax)
            found = colors_for(scene, axes, name)
            if not found or not (label or numbers):
                continue
            what = m.draw("what")
            owner = list(found)[int(m.rng.integers(len(found)))]
            c = found[owner]
            colored = [part for part, on in (("label", label), ("numbers", numbers)) if on and part in what]
            for key, value in (("axes", name), ("curve", owner if isinstance(owner, (int, np.integer)) else None),
                               ("color", c), ("colored", colored)):
                m.record(key, value)
            if "label" in colored:
                ax.yaxis.label.set_color(c)
            if "numbers" in colored:
                ax.tick_params(axis="y", which="both", labelcolor=c)
                ax.yaxis.get_offset_text().set_color(c)
    scene.on("draw_final", color)


MUTATOR = Mutator(
    number=44, _stream_id=66, key="axis-text-color", stage="draw", title="Color of the numbers and label of an axis",
    apply=apply,
    params={"what": Choice(WHAT)},
)
