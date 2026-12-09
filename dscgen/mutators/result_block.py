"""Item 123, result-block: the right answers of peaks are written inside the axes, in a corner not taken by another
text block (the legend, corner texts), else in any corner, at random: lines on one peak of the plot drawn at random,
or a table with a header and a row for each curve that has peaks, on one of its peaks drawn at random. The table has a
column of curve names only when every one of its curves has its name shown on the plot (in the legend or at the curve);
otherwise a row's name would point to nothing. The numbers are the onset and the peak (°C or K, as the x axis) and, if
drawn, the area (ΔH, J/g), with the digits drawn for the plot. Every cell is a corner text of its own, owned by its
row's peak (the header's by none): each row's first cell is stacked in the corner (texts.text_in_corner) and, once the
layout is final, the cells are set in columns by their measured widths, so the columns line up in any font a styling
item gives the corner texts. A frame may go round the block. With no peak on the plot there is no block."""
from matplotlib.patches import Rectangle

from ..mutator import Mutator
from ..params import Choice, IntRange
from ..texts import free_corner, text_in_corner

FORMS = ("lines", "table")
NUMBERS = {"onset and peak": ("Onset", "Peak"), "onset, peak and area": ("Onset", "Peak", "Area")}
FONT = {"fontfamily": "monospace", "fontsize": 8}
COLUMN_GAP_PT = 6.0   # between columns
FRAME_PAD_PT = 3.0


def numbers(scene, ev, names, decimals):
    """(name, value text, unit) of an event's right answers: onset and peak in the x axis's unit, area in J/g."""
    t, u = ev.truth, scene.units
    values = {"Onset": (u.x(t["onset_C"]), u.x_unit), "Peak": (u.x(t["peak_C"]), u.x_unit), "Area": (t["dH"], "J/g")}
    return [(name, scene.number(values[name][0], decimals), values[name][1]) for name in names]


def lines_block(scene, c, ev, names, decimals):
    """Rows [(cells, curve, event)] and the alignment of each column: name, number, unit for each number."""
    rows = [([n, v, unit], c, ev) for n, v, unit in numbers(scene, ev, names, decimals)]
    return rows, ("left", "right", "left")


def table_block(scene, picks, names, decimals, named):
    """Rows [(cells, curve, event)], a header first, and the alignment of each column: the curves' names (when
    named) and a column per number."""
    units = {"Onset": scene.units.x_unit, "Peak": scene.units.x_unit, "Area": "J/g"}
    rows = [(([""] if named else []) + [f"{n}, {units[n]}" for n in names], None, None)]
    rows += [(([c.name] if named else []) + [v for _, v, _ in numbers(scene, ev, names, decimals)], c, ev)
             for c, ev in picks]
    return rows, (("left",) if named else ()) + ("right",) * len(names)


def names_shown(scene, curves):
    """Whether every curve's name is shown on the plot: a text of the group "curve names" belongs to it (a legend
    entry or a name at the curve)."""
    return all(c.name and scene.texts.artists("curve names", curve=c) for c in curves)


def set_columns(fig, rows, align, upper, left):
    """Once the layout is final: the cells of each row at its first cell's height, in columns as wide as their widest
    cell, COLUMN_GAP_PT apart, each cell aligned in its column; the block starts at the corner's anchor on a left
    corner and ends at it on a right one."""
    renderer = fig.canvas.get_renderer()
    widths = [max(cells[k].get_window_extent(renderer).width for cells in rows) * 72 / fig.dpi
              for k in range(len(align))]
    total = sum(widths) + COLUMN_GAP_PT * (len(widths) - 1)
    for cells in rows:
        x, y = (0.0 if left else -total), cells[0].xyann[1]  # the first cell's height, kept off a legend by the core
        for cell, width, how in zip(cells, widths, align):
            cell.set_ha(how)
            cell.set_va("top" if upper else "bottom")
            cell.xyann = (x if how == "left" else x + width, y)
            x += width + COLUMN_GAP_PT


def frame_round(fig, ax, cells):
    """A frame round the cells' boxes, FRAME_PAD_PT out, in figure fractions."""
    renderer, to_frac = fig.canvas.get_renderer(), fig.transFigure.inverted().transform
    boxes = [a.get_window_extent(renderer) for a in cells]
    pad = FRAME_PAD_PT * fig.dpi / 72
    (x0, y0), (x1, y1) = to_frac([[min(b.x0 for b in boxes) - pad, min(b.y0 for b in boxes) - pad],
                                  [max(b.x1 for b in boxes) + pad, max(b.y1 for b in boxes) + pad]])
    ax.add_artist(Rectangle((x0, y0), x1 - x0, y1 - y0, transform=fig.transFigure, fill=False, edgecolor="black",
                            linewidth=0.8, clip_on=False))


def apply(scene, m):
    peaks = [(c, ev) for c in scene.curves for ev in c.drawn_events if not ev.is_step]
    if not peaks:
        return
    form, names = m.draw("form"), NUMBERS[m.draw("numbers")]
    decimals, frame = m.draw("decimals"), m.draw("frame") == "yes"
    picks = []
    if form == "lines":
        picks.append(peaks[int(m.rng.integers(len(peaks)))])
    else:
        for c in scene.curves:
            own = [ev for ev in c.drawn_events if not ev.is_step]
            if own:
                picks.append((c, own[int(m.rng.integers(len(own)))]))
    placed, where = [], {}

    def place(scene, fig, axes):
        if form == "lines":
            rows, align = lines_block(scene, *picks[0], names, decimals)
        else:
            named = names_shown(scene, [c for c, _ in picks])
            rows, align = table_block(scene, picks, names, decimals, named)
            m.record("names", named)
        corner = free_corner(scene, m.rng)
        upper, left = corner.startswith("upper"), corner.endswith("left")
        ax = axes["main"]
        for cells, c, ev in (rows if upper else rows[::-1]):  # lower corners stack upward
            first = text_in_corner(scene, cells[0], corner, curve=c, event=ev, **FONT)
            row = [first] + [scene.texts.add("corner texts", ax.annotate(
                cell, xy=first.xy, xycoords="axes fraction", xytext=first.xyann, textcoords="offset points",
                va=first.get_va(), **FONT), c, ev) for cell in cells[1:]]
            placed.append(row)
            m.record("text", "  ".join(cells), into=ev)
        where.update(corner=corner, upper=upper, left=left, align=align)
        m.record("corner", corner)

    def finish(scene, fig, axes):
        set_columns(fig, placed, where["align"], where["upper"], where["left"])
        if frame:
            frame_round(fig, axes["main"], [cell for row in placed for cell in row])

    scene.on("draw_curves", place)
    scene.on("draw_final", finish)


MUTATOR = Mutator(
    number=123, key="result-block", stage="draw", title="Numbers of events inside the axes", apply=apply,
    params={"form": Choice(FORMS), "numbers": Choice(tuple(NUMBERS)), "decimals": IntRange(lo=0),
            "frame": Choice(("yes", "no"))},
)
