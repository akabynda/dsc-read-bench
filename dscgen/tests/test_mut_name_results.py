"""Item 100, name-results."""
import contextlib
import csv
import io

import pytest
from matplotlib.colors import to_hex, to_rgb
from matplotlib.text import Text
from PIL import Image

from dscgen import MUTATORS, ConfigError, generate, load, make_plot
from dscgen.mutator import Mutator

from .helpers import ink, with_test_mutators
from .test_points import ink_near


def points_on_ink(s, r=2, share=0.5):
    """Every peak and Tg point has ink within r pixels, at least `share` of the ink of its curve's color (pale, gray
    and thin lines have less ink than black ones). Returns how many points were checked. The same as in
    test_mut_curve_colors."""
    a = ink(Image.open(io.BytesIO(s.output)))
    n = 0
    for name, (x, y) in zip(s.points["names"], s.image.xy):
        if name[0] in ("peak", "tg"):
            want = share * (1 - min(to_rgb(s.curves[name[1]].color)))
            assert ink_near(a, x, y, r) >= want, (s.seed, name, x, y)
            n += 1
    return n


def _probe(scene, m):
    """At the end of drawing, what the curve-name texts are, where (display pixels), whose and in which color; the
    boxes of the axes, the figure, the title and the legend. The same as in test_mut_name_place."""
    def keep(scene, fig, axes):
        fig.canvas.draw()  # lays the legend's texts out where they are drawn
        r = fig.canvas.get_renderer()
        legend = next((a.get_legend() for a in axes.values() if a.get_legend() is not None), None)
        in_legend = set() if legend is None else {id(t) for t in legend.findobj(Text)}
        names = [dict(text=a.get_text(), owner=scene.texts.owner(a)[0], box=tuple(Text.get_window_extent(a, r).extents),
                      color=to_hex(a.get_color()), in_legend=id(a) in in_legend, artist=a)
                 for a in scene.texts.artists("curve names") if a.get_visible() and a.get_text()]
        title = axes["main"].title
        scene.info["probe"] = dict(
            names=names, axes=tuple(axes["main"].bbox.extents), figure=tuple(fig.bbox.extents),
            legend=None if legend is None else tuple(legend.get_window_extent(r).extents),
            title=tuple(title.get_window_extent(r).extents) if title.get_text() else None)
    scene.on("draw_final", keep)


@contextlib.contextmanager
def probed(cfg, *more):
    """cfg with a probe mutator on (draw stage, last), which leaves what was drawn in scene.info["probe"], and any
    other test mutators given, on."""
    ms = [Mutator(9902, "test-name-probe", "draw", {}, _probe), *more]
    for m in ms:
        MUTATORS[m.key] = m
    try:
        yield cfg.update({"mutators": {m.key: {"on": True, "p": 1} for m in ms}})
    finally:
        for m in ms:
            MUTATORS.pop(m.key)


def cfg_with(curves=(2, 4), events=(0, 3), **values):
    cfg = load().only(["curve-count", "event-number", "name-place", "name-results"])
    cfg = cfg.set("curve-count", count=list(curves)).set("event-number", count=list(events))
    cfg = cfg.set("name-place", place=["legend"])
    return cfg.set("name-results", **values) if values else cfg


def names_without(cfg, seed):
    return [c.name for c in make_plot(cfg.set("name-results", on=False), seed).curves]


def test_masses():
    cfg = cfg_with(number=["mass"], decimals=[0, 3])
    for seed in range(6):
        s = make_plot(cfg, seed)
        (d,) = s.runs["name-results"].values["decimals"]
        assert 0 <= d <= 3
        want = [f"{name}, m = {c.mass_mg:.{d}f} mg" for name, c in zip(names_without(cfg, seed), s.curves)]
        assert [c.name for c in s.curves] == want == [c.label for c in s.curves]


def test_peak_temperatures_and_heats_of_a_peak_drawn_at_random():
    kept, chosen = 0, set()
    for number in ("peak temperature", "heat"):
        cfg = cfg_with((3, 4), number=[number], decimals=[1, 1])
        for seed in range(10):
            s = make_plot(cfg, seed)
            for c, base in zip(s.curves, names_without(cfg, seed)):
                peaks = [ev for ev in c.drawn_events if not ev.is_step]
                if not peaks:
                    assert c.name == base and "name-results" not in c.info  # no peak: nothing added
                    kept += 1
                    continue
                (j,) = c.info["name-results"]["peak"]
                ev = c.events[j]
                assert ev in peaks
                chosen.add((len(peaks), peaks.index(ev)))
                if number == "heat":
                    assert c.name == f"{base}, ΔH = {ev.truth['dH']:.1f} J/g"
                else:
                    symbol = "Tc" if ev.kind == "crystallization" else "Tm"
                    T = s.units.x(ev.truth["peak_C"])
                    assert c.name == f"{base}, {symbol} = {T:.1f} {s.units.x_unit}"
    assert kept and {(2, 0), (2, 1)} <= chosen


def test_the_drawn_names_and_the_label_column(tmp_path):
    cfg = cfg_with((2, 3), number=["mass", "heat"])
    with probed(cfg) as probe_cfg:
        for seed in range(4):
            s = make_plot(probe_cfg, seed)
            assert sorted((n["owner"], n["text"]) for n in s.info["probe"]["names"]) == \
                [(c.index, c.name) for c in s.curves]
    out = generate(cfg, 6, 90, tmp_path / "set")
    for r in csv.DictReader(open(out / "labels.csv", encoding="utf-8")):
        assert r["label"] == make_plot(cfg, int(r["seed"])).curves[int(r["curve"])].name


def test_numbers_in_the_plots_number_style():
    with with_test_mutators() as cfg:  # test-numbers: a decimal comma, set at the draw stage
        cfg = cfg.only(["curve-count", "name-results", "test-numbers"]).set("curve-count", count=[2, 2])
        s = make_plot(cfg.set("name-results", number=["mass"], decimals=[2, 2]), 3)
        for c in s.curves:
            assert c.name.endswith(f"m = {c.mass_mg:.2f} mg".replace(".", ","))


def test_a_lone_curve_is_named_as_item_98_names_it_and_numbered():
    cfg = load().only(["name-results"]).set("name-results", number=["mass"], decimals=[1, 1])
    for seed in range(6):
        s = make_plot(cfg, seed)
        (c,) = s.curves
        named = make_plot(load().only(["name-place"]).set("name-place", place=["legend"]), seed).curves[0].name
        assert named in ("Curve 1", "Sample A", "1") and c.name == f"{named}, m = {c.mass_mg:.1f} mg"
        assert c.label == "" and s.output == make_plot(load(), seed).output  # no legend for a lone curve: not drawn


def test_points_are_on_the_drawn_lines():
    cfg = cfg_with((2, 3), (1, 2)).set("base", noise="low")
    assert sum(points_on_ink(make_plot(cfg, seed)) for seed in range(4)) >= 8


def test_limits():
    for bad in ([-1, 2], [3, 1], [0.5, 2]):
        with pytest.raises(ConfigError):
            cfg_with(decimals=bad)
    with pytest.raises(ConfigError, match="not among the options"):
        cfg_with(number=["width"])
