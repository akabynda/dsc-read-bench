"""Item 89, result-block: the right answers of peaks are written inside the axes, in a corner not taken by another
text block (the legend, corner texts), else in any corner, at random: lines on one peak of the plot drawn at random,
or a table with a header and a row for each curve that has peaks, on one of its peaks drawn at random. The table has a
column of curve names only when every one of its curves has its name shown on the plot (in the legend or at the curve);
otherwise a row's name would point to nothing. The numbers are the onset and the peak (°C or K, as the x axis) and, if
drawn, the area (ΔH, J/g), with the digits drawn for the plot. Every cell is a corner text of its own, owned by its
row's peak (the header's by none): each row's first cell is stacked in the corner (texts.text_in_corner) and, once the
layout is final, the cells are set in columns by their measured widths, so the columns line up in any font a styling
item gives the corner texts. A frame may go round the block. With no peak on the plot there is no block."""
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox

from ..event_texts import chosen_events
from ..mutator import Mutator
from ..params import Choice, IntRange
from ..texts import free_corner, text_box, text_in_corner

FORMS = ("lines", "table")
NUMBERS = {"onset and peak": ("Onset", "Peak"), "onset, peak and area": ("Onset", "Peak", "Area")}
FONT = {"fontfamily": "monospace", "fontsize": 8}
COLUMN_GAP_PT = 6.0   # between columns
FRAME_PAD_PT = 3.0
FRAME_LINE_PT = 0.8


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
    rows += [(([(c.parent or c).name] if named else []) + [v for _, v, _ in numbers(scene, ev, names, decimals)], c, ev)
             for c, ev in picks]
    return rows, (("left",) if named else ()) + ("right",) * len(names)


def names_shown(scene, curves):
    """Whether every curve's name is shown on the plot: a text of the group "curve names" belongs to it (a legend
    entry or a name at the curve)."""
    return all((c.parent or c).name and scene.texts.artists("curve names", curve=c) for c in curves)


def set_columns(fig, rows, align, upper, left):
    """Once the layout is final: the cells of each row at its first cell's height, in columns as wide as their widest
    cell, COLUMN_GAP_PT apart, each cell aligned in its column; the block starts at the corner's anchor on a left
    corner and ends at it on a right one."""
    renderer = fig.canvas.get_renderer()
    widths = [max(text_box(cells[k], renderer).width for cells in rows) * 72 / fig.dpi
              for k in range(len(align))]
    total = sum(widths) + COLUMN_GAP_PT * (len(widths) - 1)
    for cells in rows:
        x, y = (0.0 if left else -total), cells[0].xyann[1]  # the first cell's height, kept off a legend by the core
        for cell, width, how in zip(cells, widths, align):
            cell.set_ha(how)
            cell.set_va("top" if upper else "bottom")
            cell.xyann = (x if how == "left" else x + width, y)
            x += width + COLUMN_GAP_PT


def frame_round(fig, ax, cells, dpi):
    """Keep the original frame unless the saved font metrics would put a cell against its stroke."""
    def extent():
        renderer = fig.canvas.get_renderer()
        return Bbox.union([text_box(a, renderer) for a in cells if a.get_text()])

    old = fig.dpi
    bounds = extent().padded(FRAME_PAD_PT * old / 72)
    if dpi != old:
        try:
            fig.set_dpi(dpi)
            saved = extent().padded(1 + FRAME_LINE_PT * dpi / 144)  # half the stroke plus antialiasing
            bounds = Bbox.union([bounds, Bbox.from_extents(*(saved.extents * old / dpi))])
        finally:
            fig.set_dpi(old)
    box = bounds.transformed(fig.transFigure.inverted())
    return ax.add_artist(Rectangle(box.p0, box.width, box.height, transform=fig.transFigure, fill=False,
                                   edgecolor="black", linewidth=FRAME_LINE_PT, clip_on=False))


def apply(scene, m):
    peaks = chosen_events(scene, m, "all", keep=lambda ev: not ev.is_step)
    if not peaks:
        return
    form, names = m.draw("form"), NUMBERS[m.draw("numbers")]
    decimals, frame = m.draw("decimals"), m.draw("frame") == "yes"
    picks = []
    if form == "lines":
        picks.append(peaks[int(m.rng.integers(len(peaks)))])
    else:
        picks = chosen_events(scene, m, "one per curve", keep=lambda ev: not ev.is_step)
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
            for cell in row:
                cell.set(**scene.texts.styles["corner texts"])
            scene.texts.corner_row(first, row)
            scene.texts.stack_corners(fig)
            placed.append(row)
            m.record("text", "  ".join(cells), into=ev)
        where.update(corner=corner, upper=upper, left=left, align=align)
        m.record("corner", corner)

    def finish(scene, fig, axes):
        set_columns(fig, placed, where["align"], where["upper"], where["left"])
        scene.texts.corner_block(placed, pad_pt=FRAME_PAD_PT + FRAME_LINE_PT / 2 if frame else 0)
        scene.texts.separate(fig)  # the full row width now determines whether it meets a legend
        if frame:
            cells = [cell for row in placed for cell in row]
            scene.texts.corner_frame(cells[0], frame_round(fig, axes["main"], cells, scene.panels[0].spec.dpi))

    scene.on("draw_curves", place)
    scene.on("draw_final", finish)


MUTATOR = Mutator(
    number=89, _stream_id=123, key="result-block", stage="draw", title="Numbers of events inside the axes",
    apply=apply,
    params={"form": Choice(FORMS), "numbers": Choice(tuple(NUMBERS)), "decimals": IntRange(lo=0),
            "frame": Choice(("yes", "no"))},
)
