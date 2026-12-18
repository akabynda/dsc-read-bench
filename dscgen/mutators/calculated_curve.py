"""Item 29, calculated-curve: over one random measured curve, at its height, a calculated curve is drawn: the same
background and events without noise, each event's height multiplied by ζ and its place moved by υ times its width,
ζ and υ drawn for each event. The line has its own color and contributes rows only to the visual table.
Its name, "Calculated", is in the legend. When the plot has none and the names go in a legend, one is put
in a free corner."""
from matplotlib.colors import to_hex

from ..draw import LineSpec
from ..mutator import Mutator
from ..params import FloatRange
from ..stages import PALETTE
from ..texts import free_corner

NAME = "Calculated"
LEGEND_FONTSIZE = 8  # the size of the core's legend of several curves


def used_colors(spec):
    """Colors of the lines already planned: those given, and matplotlib's cycle colors C0, C1, ... for the curves drawn
    without one."""
    used, auto = set(), 0
    for line in spec.lines:
        if "color" in line.kw:
            used.add(to_hex(line.kw["color"]))
        elif line.color_of is None:
            used.add(to_hex(f"C{auto % 10}"))
            auto += 1
    return used


def apply(scene, m):
    k = int(m.rng.integers(len(scene.curves)))
    m.record("curve", k)
    c = scene.curves[k]
    calculated = c.baseline_at(c.T)
    for ev in c.drawn_events:
        zeta, upsilon = m.draw("height"), m.draw("shift")
        calculated = calculated + zeta * ev.profile(c.T - upsilon * ev.p["width_K"])
    spec = scene.spec
    axes = next((line.axes for line in spec.lines if line.curve == k and not line.branch), "main")
    free = [col for col in PALETTE if to_hex(col) not in used_colors(spec)] or list(PALETTE)
    color = free[int(m.rng.integers(len(free)))]
    m.record("color", to_hex(color))
    kw = {"color": color, "lw": c.line_kw.get("lw", 1.2), "label": NAME}
    line = LineSpec(None, scene.units.x(c.T), c.y_map(calculated), kw, axes=axes)
    spec.lines.append(line)
    scene.calculated = line, c, calculated
    if spec.names == "legend" and spec.legend is None:
        corner = free_corner(scene, m.rng)
        spec.legend = {"loc": corner, "fontsize": LEGEND_FONTSIZE}
        spec.corners_taken.add(corner)
        m.record("legend", corner)


MUTATOR = Mutator(
    number=29, _stream_id=45, key="calculated-curve", stage="draw", title="Calculated curve", apply=apply,
    params={"height": FloatRange(lo=0, lo_open=True),
            "shift": FloatRange(lo=-1, hi=1, lo_open=True, hi_open=True)},
)
