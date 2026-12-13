"""Item 75, panels: the figure holds several plots in rows and columns. The mutator sets the grid of panel 0,
scene.grid = (rows, columns); the core makes every further panel on its own streams, draws them row by row into one
figure that grows by the columns and rows, and runs the image stage once on it (dscgen/README.md, Panels). The number
of rows is drawn from those that can make two panels or more with the columns allowed, then the columns from those
that give at least two panels with it. Declared shared, so every panel draws the same grid and records it."""
from ..mutator import Mutator
from ..params import IntRange


def check(settings):
    if settings["rows"][1] * settings["cols"][1] < 2:
        return "the figure needs at least two panels: B of rows times B of cols must be at least 2"


def draw_grid(m):
    """(rows, columns) with rows · columns ≥ 2: rows uniform over the values of its interval that some number of
    columns makes two panels with, then columns uniform over those that make two panels with the rows drawn."""
    rows_p, cols_p = m.mutator.params["rows"], m.mutator.params["cols"]
    most_cols = m.settings["cols"][1]
    while (rows := rows_p.draw(m.rng, m.settings["rows"])) * most_cols < 2:
        pass
    while rows * (cols := cols_p.draw(m.rng, m.settings["cols"])) < 2:
        pass
    m.record("rows", rows)
    m.record("cols", cols)
    return rows, cols


def apply(scene, m):
    grid = draw_grid(m)
    if scene.panel == 0:  # the figure's grid is read on panel 0
        scene.grid = grid


MUTATOR = Mutator(
    number=75, _stream_id=107, key="panels", stage="plot", title="Several plots in one figure",
    apply=apply, check=check,
    shared=True, params={"rows": IntRange(lo=1), "cols": IntRange(lo=1)},
)
