"""Item 99, inset-other: inside the axes, in the corner where least is drawn, a small plot of something else, with its
own axes, numbers and labels: points along a random straight line, or a random smooth line. Its size is a share of the
plot's axes. The corner is chosen once the axes' limits are final, after the other items' draw_labels callbacks: the
lines, texts, legends and other insets drawn by then are marked on a grid over the axes, and the corner whose place,
with the inset's numbers and labels, holds the fewest marked cells wins. The inset is an axes without rows
(scene.add_inset); the core flags the points it covers."""
from ..zooms import place_corner
import numpy as np

from ..mutator import Mutator
from ..numbers import install
from ..params import Choice, FloatRange

AXES = "inset-other"
CORNERS = ("upper left", "upper right", "lower left", "lower right")
TICK_SIZE = 6        # points: the inset's tick numbers and labels
# What such insets show in DSC papers (survey: enthalpy against grinding time, cocrystal-09-fig3-a-imc): x and y labels.
LABELS = (("Time (h)", "ΔH (J/g)"), ("Time (min)", "Onset (°C)"), ("Heating rate (K/min)", "Peak (°C)"),
          ("Content (wt%)", "Tg (°C)"), ("Pressure (MPa)", "Tm (°C)"), ("Cycle", "ΔH (J/g)"))
X_SPANS = (1, 5, 10, 20, 30, 50, 100)


def random_data(rng, kind):
    """x, y and the marker of the inset's data, all y above 0: 4 to 8 points along a random straight line with a
    little scatter, or a smooth line of 200 points, the sum of three random Gaussian bumps on a level, each at most a
    quarter of it."""
    span = float(X_SPANS[int(rng.integers(len(X_SPANS)))])
    level = float(rng.uniform(1, 100))
    if kind == "points":
        n = int(rng.integers(4, 9))
        x = np.sort(rng.uniform(0.03, 1, n)) * span
        y = level + rng.uniform(-0.8, 0.8) * level * x / span + rng.normal(0, 0.03 * level, n)
        return x, y, "s"
    x = np.linspace(0, span, 200)
    y = np.full(x.size, level)
    for _ in range(3):
        center, width = rng.uniform(0, span), rng.uniform(0.1, 0.4) * span
        y += rng.uniform(-0.25, 0.25) * level * np.exp(-0.5 * ((x - center) / width) ** 2)
    return x, y, ""


def apply(scene, m):
    kind, size = m.draw("data"), m.draw("size")
    x, y, marker = random_data(m.rng, kind)
    xlabel, ylabel = LABELS[int(m.rng.integers(len(LABELS)))]
    m.record("labels", [xlabel, ylabel])
    order = [CORNERS[i] for i in m.rng.permutation(len(CORNERS))]  # ties go to the first in a random order

    def fill(scene, inset):
        if marker:
            inset.plot(x, y, ls="none", marker=marker, ms=4, color="black")
        else:
            inset.plot(x, y, color="black", lw=1)
        size_pt = scene.texts.styles["tick numbers"].get("fontsize", TICK_SIZE)
        inset.tick_params(labelsize=size_pt)
        inset.set_xlabel(xlabel, fontsize=TICK_SIZE)
        inset.set_ylabel(ylabel, fontsize=TICK_SIZE)
        for label in (inset.xaxis.label, inset.yaxis.label):  # as the group's style will draw them, before measuring
            label.set(**scene.texts.styles["axis labels"])
        install(inset, {}, scene.spec.numbers)

    def prepare(scene, fig, axes):
        inset = scene.add_inset(AXES, (0.3, 0.3, size, size))
        fill(scene, inset)
        scene.configure_axes(AXES)
        inset.set_visible(False)  # score each inset before drawing it over the others

    def place(scene, fig, axes):
        place_corner(scene, m, axes[AXES], size, CORNERS, order)

    # placed after every other draw_labels callback registered by then, so that it sees what they draw
    scene.on("draw_curves", lambda scene, fig, axes: scene.on("draw_labels", prepare))
    scene.on("draw_final", place)


MUTATOR = Mutator(
    number=99, _stream_id=133, key="inset-other", stage="draw", title="Inset of other data", apply=apply,
    params={"data": Choice(("points", "line")), "size": FloatRange(lo=0, hi=0.5, lo_open=True, hi_open=True)},
)
