"""Item 102, name-color."""
import contextlib

import pytest
from matplotlib.colors import to_hex
from matplotlib.text import Text

from dscgen import MUTATORS, ConfigError, load, make_plot
from dscgen.mutator import Mutator

from .helpers import with_test_mutators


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


def cfg_with(curves=(2, 4), place=("legend", "start", "letters", "outside right"), **values):
    cfg = load().only(["curve-count", "name-place", "names-heading", "name-color"])
    cfg = cfg.set("curve-count", count=list(curves)).set("name-place", place=list(place))
    return cfg.set("name-color", **values) if values else cfg


def test_names_in_their_curves_colors():
    for colored, painted in (("name", True), ("all", True), ("event texts", False)):
        with probed(cfg_with(colored=[colored])) as cfg:
            for seed in range(6):
                s = make_plot(cfg, seed)
                names = s.info["probe"]["names"]
                assert len(names) >= len(s.curves)
                for n in names:
                    if n["owner"] is None:
                        assert n["color"] == "#000000"  # the heading belongs to no curve
                    else:
                        assert n["color"] == (s.curves[n["owner"]].color if painted else "#000000"), (colored, n)


def test_texts_at_events():
    with with_test_mutators() as cfg:  # test-texts: two texts beside each event of curve 0, its name at its start
        cfg = cfg.only(["test-texts", "name-color"]).set("base", style="report")  # red lines
        with probed(cfg) as cfg:
            for colored in ("name", "event texts", "all"):
                for seed in range(3):
                    s = make_plot(cfg.set("name-color", colored=[colored]), seed)
                    red = s.curves[0].color
                    assert red == "#d62728"
                    events = [a for a in s.texts.artists("event texts")]
                    assert len(events) == 2 * len(s.curves[0].drawn_events) > 0
                    assert {a.get_color() for a in events} == {red if colored != "name" else "black"}
                    (name,) = s.info["probe"]["names"]
                    assert name["color"] == (red if colored != "event texts" else "#000000")


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        cfg_with(colored=["title"])
