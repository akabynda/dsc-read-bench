"""Item 101, names-heading."""
import contextlib

import pytest
from matplotlib.colors import to_hex
from matplotlib.text import Text

from dscgen import MUTATORS, ConfigError, PlotFailed, load, make_plot
from dscgen.mutator import Mutator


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


def overlap(a, b, tol=0.5):
    return a[0] < b[2] - tol and b[0] < a[2] - tol and a[1] < b[3] - tol and b[1] < a[3] - tol

LISTS = {"letter": ("Sample", "Samples"), "number": ("Sample", "Samples"), "substance": ("Sample", "Samples"),
         "composition": ("Composition", "Content"), "time": ("Time", "Milling time")}


def cfg_with(curves=(1, 4), place=("legend",), kind=None):
    on = ["curve-count", "name-place", "names-heading"] + (["name-text"] if kind else [])
    cfg = load().only(on).set("curve-count", count=list(curves)).set("name-place", place=list(place))
    return cfg.set("name-text", kind=[kind]) if kind else cfg


def headings(s):
    return [n for n in s.info["probe"]["names"] if n["owner"] is None]


def made(cfg, seeds):
    """The plots of these seeds that could be made (names that cannot be kept apart fail a plot, item 98)."""
    out = []
    for seed in seeds:
        try:
            out.append(make_plot(cfg, seed))
        except PlotFailed:
            pass
    return out


def test_the_legend_title_for_each_kind_of_names():
    seen = set()
    for kind in (None, *LISTS):
        with probed(cfg_with(kind=kind)) as cfg:
            for seed in range(4):
                s = make_plot(cfg, seed)
                (text,) = s.runs["names-heading"].values[{"composition": "composition", "time": "time"}.get(kind,
                                                                                                         "words")]
                assert text in LISTS[kind or "letter"]
                (h,) = headings(s)  # a lone curve's legend too
                assert h["text"] == text and h["in_legend"] and h["artist"] is h["artist"].axes.get_legend().get_title()
                legend_names = [n for n in s.info["probe"]["names"] if n["owner"] is not None]
                assert all(h["box"][1] >= n["box"][3] - 0.5 for n in legend_names)  # over the names
                seen.add(text)
    assert seen == {"Sample", "Samples", "Composition", "Content", "Time", "Milling time"}


def test_over_the_names_right_of_the_frame():
    with probed(cfg_with((3, 6), place=["outside right"], kind="time")) as cfg:
        plots = made(cfg, range(8))
        assert len(plots) >= 6
        for s in plots:
            (h,) = headings(s)
            names = [n for n in s.info["probe"]["names"] if n["owner"] is not None]
            top = max(names, key=lambda n: n["box"][3])
            assert h["text"] in LISTS["time"] and abs(h["box"][0] - top["box"][0]) < 0.5  # in the names' column
            assert 0 <= h["box"][1] - top["box"][3] < 6  # just over the highest name
            assert not any(overlap(h["box"], n["box"]) for n in names)
            figure, title = s.info["probe"]["figure"], s.info["probe"]["title"]
            assert h["box"][3] <= figure[3] and figure[0] - 0.5 <= title[0] and title[2] <= figure[2] + 0.5


def test_no_heading_for_names_one_by_one_or_none():
    with probed(cfg_with((2, 4), place=["start", "end", "above", "aside with a line", "none"])) as cfg:
        for s in made(cfg, range(8)):
            assert headings(s) == []


def test_a_lone_curve_without_a_legend_is_not_changed():
    for seed in range(4):  # no item puts a lone curve's name anywhere: nothing to head
        assert make_plot(load().only(["names-heading"]), seed).output == make_plot(load(), seed).output


def test_limits():
    for name, bad in (("words", ["Specimen"]), ("composition", ["Share"]), ("time", ["Duration"])):
        with pytest.raises(ConfigError, match="not among the options"):
            cfg_with().set("names-heading", **{name: bad})
