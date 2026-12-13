"""Item 75, panels: the figure holds several plots in rows and columns. The mutator sets the grid of panel 0,
scene.grid = (rows, columns); the core makes every further panel on its own streams, draws them row by row into one
figure that grows by the columns and rows, and runs the image stage once on it (dscgen/README.md, Panels). The number
of rows is drawn from those that can make two panels or more with the columns allowed, then the columns from those
that give at least two panels with it. Declared shared, so every panel draws the same grid and records it."""
from ..feasible import draw_from
from ..mutator import Mutator
from ..params import IntRange
from ..rules import Rules
from ..texts import PANEL_LETTERS as LETTERS


def check(settings):
    if settings["rows"][1] * settings["cols"][1] < 2:
        return "the figure needs at least two panels: B of rows times B of cols must be at least 2"


def draw_grid(m, scene=None):
    """Uniform rows with a feasible column count, then uniform columns for those rows."""
    rules = scene.rules if scene is not None else Rules()
    letters = scene.runs.get("panel-letter") if scene is not None else None
    with_letters = letters and letters.applied
    reason = "The figure needs at least two panels"
    if with_letters:
        reason += f" and has letters for {len(LETTERS)} panels"
    least_cols, most_cols = m.settings["cols"]
    allowed = (2 if most_cols == 1 else 1, len(LETTERS) // least_cols if with_letters else m.settings["rows"][1])
    rows = draw_from(m, "rows", rules.constrain("panels", "rows", m.settings["rows"], allowed, reason))
    allowed = (2 if rows == 1 else 1, len(LETTERS) // rows if with_letters else most_cols)
    cols = draw_from(m, "cols", rules.constrain("panels", "cols", m.settings["cols"], allowed, reason, rows=rows))
    return rows, cols


def apply(scene, m):
    grid = draw_grid(m, scene)
    if scene.panel == 0:  # the figure's grid is read on panel 0
        scene.grid = grid


MUTATOR = Mutator(
    number=75, _stream_id=107, key="panels", stage="plot", title="Several plots in one figure",
    apply=apply, check=check,
    shared=True, params={"rows": IntRange(lo=1), "cols": IntRange(lo=1)},
)
