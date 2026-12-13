"""Item 87, rate-text: the scan rate is written inside the axes, once or at each curve. Once: in a corner not taken
by another text block (the legend, corner texts), else in any corner, at random; with different rates all of them in
curve order, one number if they are all equal, as the title lists them. At each curve: its own rate at its start of
recording (text_at_curve: the left end on heating, the right end on cooling). Rates are written with "g", in the
plot's number style, followed by the unit drawn for the plot."""
from ..mutator import Mutator
from ..params import Choice
from ..scene import PlotFailed
from ..texts import free_corner, is_drawn, text_at_curve, text_box, text_in_corner

PLACES = ("once in a corner", "at each curve")
FORMS = ("K/min", "°C/min", "°C min⁻¹")
GAP_PT = 4.0


def fit_strips(scene, fig, strips):
    """Intersect the offsets allowed by each strip at layout and output dpi, in points from the data anchor."""
    room = {}
    old = fig.dpi
    try:
        for dpi in dict.fromkeys((old, scene.panels[0].spec.dpi)):
            fig.set_dpi(dpi)
            renderer = fig.canvas.get_renderer()
            for label, name in strips:
                if not label.get_visible() or not is_drawn(label.get_window_extent(renderer)):
                    continue
                box, frame = text_box(label, renderer), label.axes.bbox
                x, y = label.axes.transData.transform(label.xy)
                inward = frame.x1 - x if label.get_ha() == "left" else x - frame.x0
                space = (frame.height - box.height, inward - box.width,
                         frame.y1 - y - box.height, y - frame.y0 - box.height)
                previous = room.get(label, [float("inf")] * 4)
                room[label] = [min(limit, v * 72 / dpi) for limit, v in zip(previous, space)]
    finally:
        fig.set_dpi(old)

    for label, name in strips:
        if label not in room:
            continue
        height, width, above, below = room[label]
        up = label.get_va() == "bottom"
        home, other = (above, below) if up else (below, above)
        if abs(label.xyann[1]) <= home and width >= 0:
            continue
        if home < GAP_PT and other > home:
            up, home = not up, other
        # If both sides are short, tuck the label just inside the edge. When it spans the start's
        # height, offset it along the recording so that the anchor itself remains clear.
        gap = GAP_PT if home >= GAP_PT else home - min(0.5, height / 2)
        dx = GAP_PT if gap <= 0 else 0
        if height <= 0 or width < dx:
            raise PlotFailed(f"panel {scene.panel}: rate {label.get_text()!r} cannot fit near its start in {name}")
        label.set_va("bottom" if up else "top")
        label.xyann = (dx if label.get_ha() == "left" else -dx, gap if up else -gap)


def apply(scene, m):
    where, unit = m.draw("place"), m.draw("form")
    strips = []

    def place(scene, fig, axes):
        style = scene.spec.numbers
        scene.texts.rate_labels = {}
        if where == "once in a corner":
            rates = [c.rate_K_per_min for c in scene.curves]
            shown = rates if len(set(rates)) > 1 else rates[:1]
            text = f"{style.list_separator.join(style.format(r, 'g') for r in shown)} {unit}"
            corner = free_corner(scene, m.rng)
            owner = scene.curves[0] if len(scene.curves) == 1 else None
            scene.texts.rate_labels[None] = text_in_corner(scene, text, corner, curve=owner)
            m.record("corner", corner)
            m.record("text", text)
            return
        for c in scene.curves:
            if c.handle is None:
                continue
            text = f"{style.format(c.rate_K_per_min, 'g')} {unit}"
            in_strip = c.axes_name.startswith("strip ")
            label = text_at_curve(scene, c, text, "start", gap_pt=GAP_PT, group="other", separate=not in_strip)
            scene.texts.rate_labels[c.index] = label
            if in_strip:
                strips.append((label, c.axes_name))
            m.record("text", text, into=c)

    def fit(scene, fig, axes):
        if strips:
            fit_strips(scene, fig, strips)

    scene.on("draw_curves", place)
    if where == "at each curve":
        scene.on("draw_final", fit)


MUTATOR = Mutator(
    number=87, _stream_id=121, key="rate-text", stage="draw", title="Rate inside the axes", apply=apply,
    params={"place": Choice(PLACES), "form": Choice(FORMS)},
)
