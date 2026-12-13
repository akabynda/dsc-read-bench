"""Shared event selection, measured extents and bounded margin growth for event annotations (items 79-83)."""
from contextlib import contextmanager

import numpy as np

from .axes import fixed_axes, line_range
from .event_layout import fit_final
from .texts import event_side, is_drawn, text_box

ROOM_PAD_PT = 3.0   # room left between the texts and the frame, points
MAX_MARGIN = 1.0    # a margin never grows beyond the drawn data's range
LAYOUT_SHARE = 0.85  # the final layout may leave the axes this share of their size when the room is made
ANCHOR_GAP_PT = 4.0


def chosen_events(scene, m, which, keep=lambda ev: True):
    """(line, event) pairs, including branches: all accepted events, or one across all lines of each curve."""
    out = []
    for c in scene.curves:
        events = [(line, ev) for line in c.lines for ev in line.drawn_events if keep(ev)]
        if events and which == "all":
            out += events
        elif events:
            out.append(events[int(m.rng.integers(len(events)))])
    return out


def plan_labels(scene, chosen):
    """Keep the selected anchors available to item 110 before the first panel is drawn."""
    if not hasattr(scene.texts, "event_anchors"):
        scene.texts.event_anchors = {}
    scene.texts.event_anchors.update((ev, line) for line, ev, *_ in chosen)


def strip_room(scene, height_pt):
    """Estimated vertical room in points beyond the tightest selected anchor in this panel's strips."""
    from .draw import event_plot_points
    strips = scene.runs.get("strips")
    anchors = getattr(scene.texts, "event_anchors", ())
    if not anchors or not strips or not strips.applied or len(scene.curves) < 2:
        return np.inf
    ranges = [line_range(c) for c in scene.curves]
    centres = np.mean(ranges, axis=1)
    spacing = np.ptp(centres) / (len(centres) - 1)
    right = scene.runs.get("right-scale")
    lim = scene.spec.limits["y"]
    room = 1.0
    for ev, line in anchors.items():
        lo, hi = ranges[line.index]
        if hi <= lo:
            continue
        y = event_plot_points(scene, line, ev)["tg" if ev.is_step else "peak"][1]
        if not lo <= y <= hi:
            continue  # a clipped point may not be drawn
        up = event_side(scene, line, ev) == "up"
        if right and right.applied and line.index in right.values["curves"][0]:
            share, place = right.values["share"][0], right.values["place"][0]
            margin = 1 - place if up != lim.inverted else place
            free = margin * (1 - share) + share * ((hi - y) if up else (y - lo)) / (hi - lo)
        elif strips.values["scales"] == ["one scale"]:
            free = 0.5 + (centres[line.index] - y) * (1 if up else -1) / spacing
        else:
            near, far = lim.margins[::-1] if up else lim.margins
            near = max(near, MAX_MARGIN)
            free = (near + ((hi - y) if up else (y - lo)) / (hi - lo)) / (1 + near + far)
        room = min(room, free)
    return height_pt * LAYOUT_SHARE * room / len(scene.curves) - ANCHOR_GAP_PT


@contextmanager
def drawn_view(scene, ax):
    """The main axes as the renderer shows them once the draw_curves hooks are done (draw.apply_limits): limits from
    spec.limits for the data drawn so far, inverted where they are; the axes are given back as they were after."""
    saved = ax.get_xlim(), ax.get_ylim(), ax.get_autoscalex_on(), ax.get_autoscaley_on()
    for name, interval, setter in (("x", ax.dataLim.intervalx, ax.set_xlim), ("y", ax.dataLim.intervaly, ax.set_ylim)):
        if not np.isfinite(interval).all():  # a container axes (strips) has no data of its own
            continue
        lim = scene.spec.limits[name]
        low, high = lim.resolve(*interval)
        setter((high, low) if lim.inverted else (low, high))
    try:
        yield
    finally:
        ax.set_xlim(saved[0])
        ax.set_ylim(saved[1])
        ax.set_autoscalex_on(saved[2])
        ax.set_autoscaley_on(saved[3])


def extent(ax, artists, pad):
    """(x_lo, x_hi), (y_lo, y_hi) in ax's data of the drawn artists' boxes, pad pixels added; None if none is drawn."""
    renderer = ax.figure.canvas.get_renderer()
    boxes = [text_box(a, renderer) if a.get_text() else a.get_window_extent(renderer)
             for a in artists if is_drawn(a.get_window_extent(renderer))]
    if not boxes:
        return None
    corners = ax.transData.inverted().transform([[min(b.x0 for b in boxes) - pad, min(b.y0 for b in boxes) - pad],
                                                 [max(b.x1 for b in boxes) + pad, max(b.y1 for b in boxes) + pad]])
    return tuple(sorted(corners[:, k]) for k in (0, 1))


def wider(margins, data, reach, free=(True, True)):
    """The margins (shares of the data's range below and above) widened, up to MAX_MARGIN, so that `reach` (low, high)
    lies inside even if the final layout leaves the axes LAYOUT_SHARE of their size: what reaches beyond the data is
    sizes in points, which take that much more of the axes then. Only the sides marked free change. None when nothing
    changes."""
    lo, hi = data
    if not hi > lo:
        return None
    need = (min(MAX_MARGIN, (lo - reach[0]) / (hi - lo) / LAYOUT_SHARE),
            min(MAX_MARGIN, (reach[1] - hi) / (hi - lo) / LAYOUT_SHARE))
    new = tuple(max(m, n) if f else m for m, n, f in zip(margins, need, free))
    return new if any(n > m + 1e-6 for m, n in zip(margins, new)) else None


def make_room(scene, artists, pad_pt=ROOM_PAD_PT):
    """Widen the margins of each axes the artists are on until the drawn ones lie inside its frame with pad_pt to
    spare. The main axes' margins are data (spec.limits; a side with an explicit limit is left as it is); another
    axes has its y limits set from its data. Twin axes fit their combined texts so that separation has room on both
    scales. A text not drawn, its point outside the limits, is left out. From a draw_curves hook."""
    fixed = {scene.axes[name] for name in fixed_axes(scene)}
    strips = scene.runs.get("strips")
    if strips and strips.values.get("scales") == ["one scale"]:
        fixed.update(ax for name, ax in scene.axes.items() if name.startswith("strip "))
    groups = {}
    for a in artists:
        if a.get_visible() and a.axes is not None:
            groups.setdefault(id(a.axes), (a.axes, []))[1].append(a)
    main = scene.axes["main"]
    for _ in range(8):  # fit all scales together: collision offsets depend on every line in a shared frame
        changed = False
        with drawn_view(scene, main):
            scene.texts.separate(main.figure, group="event texts")
            for ax, _ in groups.values():
                if ax in fixed:
                    continue  # Keep 35's relative heights and 62's equal intervals.
                # Twin axes share physical room even though their numbers differ.
                group = [a for other, texts in groups.values()
                         if np.allclose(other.bbox.bounds, ax.bbox.bounds) for a in texts]
                reach = extent(ax, group, pad_pt * ax.figure.dpi / 72)
                if ax is main:
                    for k, name in enumerate(("x", "y")):
                        lim = scene.spec.limits[name]
                        data = ax.dataLim.intervalx if name == "x" else ax.dataLim.intervaly
                        new = reach and wider(lim.margins, data, reach[k], [v is None for v in lim.limits])
                        if new:
                            lim.margins, changed = new, True
                    continue
                lo, hi = ax.dataLim.intervaly
                low, high = sorted(ax.get_ylim())
                if not hi > lo:
                    continue
                margins = ((lo - low) / (hi - lo), (high - hi) / (hi - lo))
                new = reach and wider(margins, (lo, hi), reach[1])
                if new:
                    limits = (lo - new[0] * (hi - lo), hi + new[1] * (hi - lo))
                    ax.set_ylim(limits[::-1] if ax.yaxis_inverted() else limits)
                    changed = True
        if not changed:
            break


def refit_after_zoom(scene):
    """Recheck the event marks at the new data scale before the fragment's final limits are recorded."""
    texts = scene.texts.artists("event texts")
    if texts:
        arrows = [a for ax in scene.axes.values() for a in ax.texts
                  if getattr(a, "arrow_patch", None) is not None and scene.texts.owner(a)[1] is not None]
        make_room(scene, texts + arrows)


def fit_labels(scene, placed, run=None, words=()):
    """Reserve room now, then fit all event labels once after arrow lengths and styles are known."""
    if not placed:
        return
    for artist in placed:
        # A provisional overhang must not shrink every panel in tight_layout.
        artist.set_in_layout(False)
    labels = scene.texts.artists("event texts")
    make_room(scene, labels)
    if not hasattr(scene.texts, "event_options"):
        # Registered during draw_curves, after item 83's exact arrow lengths and before draw_labels callbacks.
        scene.texts.event_options = []
        scene.on("draw_final", fit_final)
    if run is not None:
        # These choices are binary and panel-wide. Neither rotation nor spelling changes the chosen events.
        if len(run.settings["rotation"]) > 1:
            scene.texts.event_options.append((run, "rotation", [(a, None) for a in placed]))
        for kind in dict.fromkeys(k for k, ev in words):
            if len(run.settings[kind]) > 1:
                targets = [(a, ev) for a, (k, ev) in zip(placed, words) if k == kind]
                scene.texts.event_options.append((run, kind, targets))


EVENT_MARKS = ("event-temperature", "event-heat", "event-word", "event-letter", "event-arrow")  # items 79-83


def warn(settings, cfg):
    """Three or more of items 79-83 on together stack many texts at an event; a plot whose texts need more room
    than the margin cap (a whole data range) is skipped. The figures quoted were measured with event-number and
    curve-count on, from the protocol."""
    on = [key for key in EVENT_MARKS if cfg.mutators.get(key, {}).get("on")]
    if len(on) < 3:
        return []
    return [f"{len(on)} of items 79-83 on together ({', '.join(on)}): the texts stacked at an event may need more "
            f"room than the margin cap (a whole data range), and such plots are skipped (PlotFailed); measured with "
            f"all five on: 21 of 60 plots skipped with up to 15 curves, 7 of 40 with one curve; each alone: 0 of 40"]
