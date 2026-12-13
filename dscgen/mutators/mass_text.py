"""Item 86, mass-text: the sample mass is written inside the axes, in a corner not taken by another text block (the
legend, corner texts), else in any corner, at random. With several curves their masses stand in curve order in one
text, as the title lists them: written as str() writes them, in the plot's number style ("5,2; 7,1 mg" with a decimal
comma). The text is one of three forms drawn for the plot."""
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.text import Text

from ..event_texts import LAYOUT_SHARE, MAX_MARGIN, ROOM_PAD_PT
from ..mutator import Mutator
from ..params import Choice
from ..scene import PlotFailed
from ..texts import free_corner, text_box, text_in_corner

FORMS = ("{m} mg", "m = {m} mg", "Sample mass: {m} mg")


def wrap_masses(scene, artist, corner):
    """Keep punctuation with its mass and mg with the last one. Allow for layout and font hinting at save DPI."""
    fig, frame = artist.figure, artist.axes.bbox
    dpi = scene.panels[0].spec.dpi
    renderer = RendererAgg(1, 1, dpi)
    scale = fig.dpi / dpi

    def extent():
        return Text.get_window_extent(artist, renderer, dpi=dpi)

    width = LAYOUT_SHARE * frame.width
    if extent().width * scale <= width:
        return
    sep = scene.spec.numbers.list_separator
    parts = artist.get_text().split(sep)
    lines, line = [], ""
    for i, part in enumerate(parts):
        part += sep.rstrip() if i + 1 < len(parts) else ""
        candidate = f"{line} {part}" if line else part
        artist.set_text(candidate)
        if line and extent().width * scale > width:
            lines.append(line)
            line = part
        else:
            line = candidate
    artist.set_text("\n".join([*lines, line]))
    if not lines or not any(c.axes_name == "main" for c in scene.curves):
        return
    # A margin m occupies m / (1 + m + opposite margin) of the frame.
    lim = scene.spec.limits["y"]
    side = int(corner.startswith("upper") != lim.inverted)
    if lim.limits[side] is None:
        height = max(extent().height * scale, text_box(artist, fig.canvas.get_renderer()).height)
        share = 1 - artist.xy[1] if corner.startswith("upper") else artist.xy[1]
        share += (height + ROOM_PAD_PT * fig.dpi / 72) / (LAYOUT_SHARE * frame.height)
        margins = list(lim.margins)
        need = share * (1 + margins[1 - side]) / (1 - share) if share < 1 else MAX_MARGIN
        margins[side] = max(margins[side], min(need, MAX_MARGIN))
        lim.margins = tuple(margins)


def apply(scene, m):
    form = m.draw("form")

    def place(scene, fig, axes):
        style = scene.spec.numbers
        text = form.replace("{m}", style.list_separator.join(style.format(c.mass_mg) for c in scene.curves))
        corner = free_corner(scene, m.rng)
        owner = scene.curves[0] if len(scene.curves) == 1 else None  # several masses: the plot's, no one curve's
        artist = text_in_corner(scene, text, corner, curve=owner)
        scene.texts.mass_label = artist
        wrap_masses(scene, artist, corner)

        def check(scene, fig, axes):
            old = fig.dpi
            try:
                fig.set_dpi(scene.panels[0].spec.dpi)
                box = text_box(artist, RendererAgg(1, 1, fig.dpi))
                if not all(artist.axes.bbox.contains(x, y) for x, y in box.get_points()):
                    raise PlotFailed("mass text: the list does not fit inside the axes")
            finally:
                fig.set_dpi(old)
        scene.on("draw_final", check)
        m.record("corner", corner)
        m.record("text", text)
    scene.on("draw_curves", place)


MUTATOR = Mutator(
    number=86, _stream_id=120, key="mass-text", stage="draw", title="Mass inside the axes", apply=apply,
    params={"form": Choice(FORMS)},
)
