"""Drawn-label probes and placement checks shared by mutator tests."""
import contextlib

from matplotlib.text import Text

from dscgen import MUTATORS, load
from dscgen.labels import columns, rows
from dscgen.mutator import Mutator


def _probe(scene, m):
    """What the figure shows, measured after the last hook: texts, rotations, alignments, boxes in figure fractions."""
    def keep(scene, fig, axes):
        ax = axes["main"]
        fig.canvas.draw()  # the labels' places are updated when drawn
        renderer = fig.canvas.get_renderer()
        to_frac = fig.transFigure.inverted().transform

        def box(artist):
            return tuple(float(v) for v in to_frac(artist.get_window_extent(renderer).get_points()).ravel())

        def union(artists):
            boxes = [box(a) for a in artists if a.get_text()]
            return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes),
                    max(b[3] for b in boxes)) if boxes else None

        def shown(labels, values, view):  # the numbers inside the axis's limits
            lo, hi = sorted(view)
            return [t for t, v in zip(labels, values) if lo <= v <= hi]

        xl, yl = ax.xaxis.label, ax.yaxis.label
        scene.info["probe"] = dict(
            xlabel=xl.get_text(), ylabel=yl.get_text(), xbox=box(xl), ybox=box(yl),
            yrotation=yl.get_rotation(), yalign=(yl.get_horizontalalignment(), yl.get_verticalalignment()),
            xposition=xl.get_position(), yposition=yl.get_position(),
            axes=tuple(float(v) for v in ax.get_position().extents),
            xticks=union(shown(ax.get_xticklabels(), ax.get_xticks(), ax.get_xlim())),
            yticks=union(shown(ax.get_yticklabels(), ax.get_yticks(), ax.get_ylim())),
            other=[(t.get_text(), t.get_rotation()) for t in scene.texts.artists("other")],
            other_boxes=[box(t) for t in scene.texts.artists("other")],
            texts=[t.get_text() for t in fig.findobj(Text) if t.get_text() and t.get_visible()],
            size=tuple(float(v) for v in fig.get_size_inches()), dpi=fig.dpi)
    scene.on("draw_final", keep)


PROBE = Mutator(number=9100, key="t-probe", stage="draw", title="probe", apply=_probe, params={})


@contextlib.contextmanager
def probing():
    """A config maker that adds the probe to every config it makes: `with probing() as cfg: cfg(keys, key={...})`
    (the keys of settings use "_" for "-" or the key itself)."""
    base = load()
    MUTATORS[PROBE.key] = PROBE
    try:
        yield lambda keys, **settings: _config(base, keys, settings)
    finally:
        MUTATORS.pop(PROBE.key, None)


def _config(base, keys, settings):
    cfg = base.only(list(keys)).update({"mutators": {PROBE.key: {"on": True, "p": 1}}})
    for key, values in settings.items():
        cfg = cfg.set(key, **values)
    return cfg


def probe(scene):
    return scene.info["probe"]


def label_rows(scene):
    return rows(scene, "x.png", columns(MUTATORS))


def flush(box_low, box_high, axes_low, axes_high, place, tol):
    """The label's extent along its axis sits at the start, the middle or the end of the axis, within tol."""
    if place == "start":
        return abs(box_low - axes_low) < tol
    if place == "end":
        return abs(box_high - axes_high) < tol
    return abs((box_low + box_high) / 2 - (axes_low + axes_high) / 2) < tol


def check_places(s, x_place, y_place):
    p = probe(s)
    width, height = (v * p["dpi"] for v in p["size"])
    x0, y0, x1, y1 = p["axes"]
    assert flush(p["xbox"][0], p["xbox"][2], x0, x1, x_place, 2 / width), (x_place, p["xbox"], p["axes"])
    assert flush(p["ybox"][1], p["ybox"][3], y0, y1, y_place, 2 / height), (y_place, p["ybox"], p["axes"])
