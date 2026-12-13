"""Item 35, right-scale: random curves are drawn on a scale on the right, an axes registered as "right" (a twin of the
main axes, on its box), so their label rows carry axis = right and that axes' limits and box. Their number is drawn
from the interval [A, B] cut to n - 1 for n curves ([min(A, n - 1), min(B, n - 1)]). Its limits put those
curves, all of their lines together, in a share of the frame's height at a place in it: from place·(1 − share) to
place·(1 − share) + share of the height from the bottom, wholly inside the frame. Its label keeps the left one's name and unit,
without its exo note. With one curve there is no right scale.

Other scales already on the right are found in the axes registry (scene.axes): every axes on the main box, the main
one included, whose vertical axis shows numbers or a label right of the frame. This scale then stands beyond them, its
spine moved outward past their extent. The curves move to the right axes when the lines exist (layout_done), and the
axes is made when the figure is (draw_axes). With strips the selected curves use their actual strip axes, each
with its own right limits, and one shared title on the right."""
from dataclasses import replace

import numpy as np

from ..axes import RIGHT_AXIS as AXES, break_lines, fixed_axes, line_range
from ..draw import text_turn
from ..mutator import Mutator
from ..params import FloatRange, IntRange
from ..scene import PlotFailed

GAP_PT = 6.0  # between this scale and another one already on the right, points
FIRST = 0  # order within the layout stage: its draw_axes hook makes the right axes before other items' hooks read
#            the lines' axes there (line-breaks, item 22, pins each line's limits on its axes)


def limits_for(low, high, share, place, inverted=False):
    """(bottom, top) limits, the value at the bottom of the frame first, that put data from low to high in
    [place·(1 − share), place·(1 − share) + share] of the height from the bottom; inverted: values grow downward."""
    span = (high - low) / share
    below = place * (1 - share) * span  # from the bottom of the frame to the data, in plot units
    if inverted:
        return high + below, high + below - span
    return low - below, low - below + span


def beyond(scene, fig, me):
    """Points by which the spine of `me` stands out from the frame's right side, to clear what other axes on the main
    box show right of it (numbers, offset text, label); 0 when nothing is there."""
    main = scene.axes["main"]
    renderer = fig.canvas.get_renderer()
    edge = main.get_window_extent(renderer).x1
    far = edge
    for ax in scene.axes.values():
        if ax is me or not ax.get_visible() or not np.allclose(ax.get_position().bounds, main.get_position().bounds):
            continue
        box = ax.yaxis.get_tightbbox(renderer)
        if box is not None and box.x1 > edge + 0.5:
            far = max(far, box.x1)
    return 0.0 if far == edge else float((far - edge) * 72 / fig.dpi + GAP_PT)


def apply(scene, m):
    n = len(scene.curves)
    if n < 2:  # with one curve there is no right scale
        scene.info["right-scale"] = "requires at least two curves"
        return
    a, b = m.settings["count"]  # at least one curve stays on the left: the interval cut to n - 1
    count = m.mutator.params["count"].draw(m.rng, [min(a, n - 1), min(b, n - 1)])
    m.record("count", count)
    chosen = sorted(int(i) for i in m.rng.choice(n, count, replace=False))
    m.record("curves", chosen)
    share, place = m.draw("share"), m.draw("place")

    def assign(scene):
        run = scene.runs.get("strips")
        if run and run.applied:
            return  # 62 assigns the real axes and records which of them to scale
        for line in scene.spec.lines:
            if line.curve in chosen:
                line.axes = AXES

    def make(scene, fig, axes):
        if any(line.axes == AXES for line in scene.spec.lines):
            scene.register_axes(AXES, axes["main"].twinx())

    def scale(scene, fig, axes):
        names = fixed_axes(scene)
        m.record("drawn", bool(names))
        if not names:
            m.record("reason", "no selected curve remains on a right axis")
            return
        for name in names:
            right = axes[name]
            on = {line.curve for line in scene.spec.lines if line.axes == name and line.curve is not None}
            ranges = [line_range(scene.curves[i]) for i in sorted(on)]
            low, high = min(lo for lo, hi in ranges), max(hi for lo, hi in ranges)
            if not high > low:
                raise PlotFailed("the curves of the right scale are flat: no scale gives them a share of the height")
            right.set_ylim(*limits_for(low, high, share, place, scene.spec.limits["y"].inverted))
            if "strip_axes" in m.values:
                right.yaxis.set_label_position("right")
        if "strip_axes" in m.values:
            scene.on("draw_labels", label)
            return  # 62 sets the strips' tick style
        look = scene.spec
        kw = {k: v for k, v in (look.tick_params or {}).items() if k in ("which", "direction", "length", "width")}
        if kw:
            right.tick_params(axis="y", **kw)
        if look.minorticks:
            right.minorticks_on()
        axes["main"].tick_params(axis="y", which="both", right=False)  # this side shows the right scale's ticks
        scene.on("draw_labels", label)  # registered now: it runs after the draw_labels hooks of the draw stage

    def label(scene, fig, axes):
        names = fixed_axes(scene)
        right, main = axes[names[0]], axes["main"]
        rotation = main.yaxis.label.get_rotation()
        text = replace(scene.spec.ylabel, exo=None).text()
        turn = text_turn(rotation)
        if turn == 0:
            right.set_ylabel(break_lines(text), rotation=0, ha="left", va="center", multialignment="center")
        else:
            right.set_ylabel(text, rotation=rotation, va="bottom" if turn == 270 else "top")
        if "strip_axes" in m.values:
            # Centre the shared title on the whole frame, with its x coordinate set by the widest right number.
            centre = main.transAxes.transform((1, 0.5))
            right.yaxis.label.set_y(right.transAxes.inverted().transform(centre)[1])
        scene.texts.apply_styles()  # measured with the fonts it is drawn in

        def place(scene, fig, axes):
            offset = beyond(scene, fig, right)
            for name in names:
                if offset:
                    axes[name].spines["right"].set_position(("outward", offset))
            m.values["outward_pt"] = [offset]

        place(scene, fig, axes)
        if scene.spec.labelpad is not None and m.values["outward_pt"][0]:
            scene.on("draw_layout", place)  # 43 may move another right label after tight_layout

    scene.on("layout_done", assign)
    scene.on("draw_axes", make)
    scene.on("draw_curves", scale)


MUTATOR = Mutator(
    number=35, _stream_id=53, key="right-scale", stage="layout", title="Some curves on a right scale",
    apply=apply, order=FIRST,
    params={"count": IntRange(lo=1), "share": FloatRange(lo=0, hi=1, lo_open=True), "place": FloatRange(lo=0, hi=1)},
)
