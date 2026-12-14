"""Item 87, rate-text: the scan rate is written inside the axes, once or at each curve. Once: in a corner not taken
by another text block (the legend, corner texts), else in any corner, at random; with different rates all of them in
curve order, one number if they are all equal, as the title lists them. At each curve: its own rate at its start of
recording (text_at_curve: the left end on heating, the right end on cooling). Rates are written with "g", in the
plot's number style, followed by the unit drawn for the plot."""
from itertools import product

import numpy as np
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.transforms import Bbox

from ..event_layout import _boxes
from ..mutator import Mutator
from ..params import Choice
from ..readability import _Mark, _contact
from ..scene import PlotFailed
from ..texts import STACK_GAP_PT, free_corner, is_drawn, text_at_curve, text_box, text_in_corner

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


def fit_names(scene, fig, rates):
    """Keep the original rates unless a stacked name or letter touches their ink at either resolution."""
    run = scene.runs.get("name-place")
    if not run or run.values.get("place") not in (["start"], ["letters"]):
        return
    names = [a for a in scene.texts.artists("curve names") if hasattr(a, "xy")]
    old, dpi = fig.dpi, scene.panels[0].spec.dpi
    hit = set()
    limits = {}
    try:
        for density in dict.fromkeys((old, dpi)):
            fig.set_dpi(density)
            renderer = fig.canvas.get_renderer()
            marks = {a: _Mark(scene.panel, "", a, text_box(a, renderer)) for a in names + rates
                     if a.get_visible() and is_drawn(a.get_window_extent(renderer))}
            for a in rates:
                if a not in marks:
                    continue
                # Intersect shifts in layout pixels. The union box can exceed either font's actual height.
                box = marks[a].box
                point = a.axes.transData.transform(a.xy)[1]
                lower, upper = limits.get(a, (-np.inf, np.inf))
                limits[a] = (max(lower, (point - box.y1 - 2 * box.height) * old / density),
                             min(upper, (point - box.y0 + 2 * box.height) * old / density))
                if any(_contact(marks[a], marks[n]) for n in names if n in marks):
                    hit.add(a)
    finally:
        fig.set_dpi(old)
    if not hit:
        return

    masks = []
    try:
        for density in dict.fromkeys((old, dpi)):
            fig.set_dpi(density)
            canvas = RendererAgg(*fig.bbox.size, density)
            for ax in scene.axes.values():
                for line in ax.lines:
                    line.draw(canvas)
            masks.append((density / old, np.asarray(canvas.buffer_rgba())[::-1, :, 3] > 0))
    finally:
        fig.set_dpi(old)
    labels = names + [a for group in ("other", "event texts", "corner texts") for a in scene.texts.artists(group)]
    boxes = {a: Bbox.from_extents(*b) for a, b in zip(labels, _boxes(fig, dpi, labels))}
    for a in rates:
        if a not in hit:
            continue
        box, frame = boxes[a], a.axes.bbox
        y = a.axes.transData.transform(a.xy)[1]
        walls = [b for other, b in boxes.items() if other is not a and b.x0 < box.x1 and box.x0 < b.x1]
        # Try the original side first. Project both searches onto an axis pointing away from the start.
        sign = 1 if a.get_va() == "bottom" else -1
        # If both sides are crowded, let the measured boxes meet. The final glyph checks still apply.
        best = distance = None
        for gap, side in product((STACK_GAP_PT * old / 72, 0), (sign, -sign)):
            low = side * y + GAP_PT * old / 72
            intervals = [sorted((side * b.y0, side * b.y1)) for b in walls]
            for start, end in sorted(intervals):
                if low < end + gap and low + box.height > start - gap:
                    low = end + gap
            shift = side * low - (box.y0 if side > 0 else box.y1)
            lower, upper = limits[a]
            if not lower <= shift <= upper:
                continue
            target = box.translated(0, shift)
            if not (frame.contains(*target.p0) and frame.contains(*target.p1)):
                continue
            if best is None:
                best = shift  # keep the first fit unless a box clears every stroke at both resolutions
            limit = upper - shift if side > 0 else shift - lower
            for extra in np.linspace(0, limit, int(np.ceil(limit * dpi / old)) + 1):
                candidate = target.translated(0, side * extra)
                if (not frame.contains(*candidate.p0) or not frame.contains(*candidate.p1)
                        or any(candidate.overlaps(b) for b in walls)):
                    break
                for factor, mask in masks:
                    x, b = np.floor(candidate.p0 * factor).astype(int)
                    r, t = np.ceil(candidate.p1 * factor).astype(int)
                    if mask[b:t, x:r].any():
                        break
                else:
                    if distance is None or low - side * y + extra < distance:
                        distance, best = low - side * y + extra, shift + side * extra
                    break
        if best is not None:
            a.xyann = a.xyann[0], a.xyann[1] + best * 72 / old
            boxes[a] = box.translated(0, best)


def apply(scene, m):
    where, unit = m.draw("place"), m.draw("form")
    labels, strips = [], []

    def place(scene, fig, axes):
        style = scene.spec.numbers
        if where == "once in a corner":
            rates = [c.rate_K_per_min for c in scene.curves]
            shown = rates if len(set(rates)) > 1 else rates[:1]
            text = f"{style.list_separator.join(style.format(r, 'g') for r in shown)} {unit}"
            corner = free_corner(scene, m.rng)
            owner = scene.curves[0] if len(scene.curves) == 1 else None
            text_in_corner(scene, text, corner, curve=owner)
            m.record("corner", corner)
            m.record("text", text)
            return
        for c in scene.curves:
            if c.handle is None:
                continue
            text = f"{style.format(c.rate_K_per_min, 'g')} {unit}"
            in_strip = c.axes_name.startswith("strip ")
            label = text_at_curve(scene, c, text, "start", gap_pt=GAP_PT, group="other", separate=not in_strip)
            labels.append(label)
            if in_strip:
                strips.append((label, c.axes_name))
            m.record("text", text, into=c)

    def fit(scene, fig, axes):
        if strips:
            fit_strips(scene, fig, strips)
        fit_names(scene, fig, labels)

    scene.on("draw_curves", place)
    if where == "at each curve":
        scene.on("draw_final", fit)


MUTATOR = Mutator(
    number=87, _stream_id=121, key="rate-text", stage="draw", title="Rate inside the axes", apply=apply,
    params={"place": Choice(PLACES), "form": Choice(FORMS)},
)
