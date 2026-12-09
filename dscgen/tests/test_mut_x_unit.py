"""Item 46, x-unit. Also the helpers the tests of the label items (46 to 147) share: a probe that measures the drawn
labels, and the points-on-ink check."""
import contextlib

import numpy as np
import pytest
from matplotlib.text import Text

from dscgen import MUTATORS, ConfigError, load, make_plot
from dscgen.labels import columns, final_points, rows
from dscgen.mutator import Mutator

from .test_mut_signal_strength import tops_on_ink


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


def check_on_ink(scene):
    """The peak or Tg point of every drawn event lies in the image and on ink of its curve's color."""
    points = [(x, y, scene.curves[name[1]].color) for name, (x, y, _, inside) in final_points(scene).items()
              if name[0] in ("peak", "tg") and inside]
    assert points
    tops_on_ink(scene.output, points)
    return len(points)


def cfg46(unit=("°C", "K"), keys=("x-unit",)):
    return load().only(list(keys)).set("x-unit", unit=list(unit))


def test_the_axis_unit_is_the_drawn_one_whatever_the_vertical_unit():
    seen = set()
    for seed in range(24):
        s, base = make_plot(cfg46(), seed), make_plot(load(), seed)
        (unit,) = s.runs["x-unit"].values["unit"]
        seen.add((unit, s.units.y_unit))
        assert s.spec.xlabel.text() == f"Temperature ({unit})" and s.units.x_unit == unit
        assert s.spec.ylabel.text() == base.spec.ylabel.text() and s.units.y_unit == base.units.y_unit
        (r,) = label_rows(s)
        assert (r["x_unit"], r["y_unit"]) == (unit, base.units.y_unit)
    assert seen == {("°C", "mW"), ("°C", "W/g"), ("K", "mW"), ("K", "W/g")}


def test_plot_unit_columns_and_the_right_answers():
    """Temperatures in the plot's unit are the base's moved by 273.15; the right answers stay in °C."""
    for seed in range(12):
        s, base = make_plot(cfg46(), seed), make_plot(load(), seed)
        (r,), (r0,) = label_rows(s), label_rows(base)
        shift = 273.15 * ((s.units.x_unit == "K") - (base.units.x_unit == "K"))
        for k in ("xlim0", "xlim1"):
            assert r[k] == pytest.approx(r0[k] + shift, abs=1e-9)
        for k in ("onset_C", "peak_C", "tg_C", "dH", "T_start_C", "event_y"):
            assert r[k] == r0[k], k
        assert r["x_step"] == pytest.approx(r0["x_step"])
        top = r["tg_C"] if r["tg_C"] is not None else r["peak_C"]
        assert r["xlim0"] < top + 273.15 * (s.units.x_unit == "K") < r["xlim1"]


def test_the_unit_stays_on_the_curve():
    for seed in range(8):
        s, base = make_plot(cfg46(["K"]), seed), make_plot(load(), seed)
        (c,), (b,) = s.curves, base.curves
        assert np.allclose(c.x, b.T + 273.15, rtol=0, atol=1e-9) and np.array_equal(c.T, b.T)
        assert np.array_equal(c.y, b.y)


def test_points_on_ink():
    for unit in ("°C", "K"):
        for seed in range(5):
            assert check_on_ink(make_plot(cfg46([unit]).set("base", noise="low"), seed))


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        cfg46(["F"])
    with pytest.raises(ConfigError, match="non-empty list"):
        cfg46([])
