"""Item 99, name-text."""
import contextlib
import csv
import io
import re

import pytest
from matplotlib.colors import to_hex, to_rgb
from matplotlib.text import Text
from PIL import Image

from dscgen import MUTATORS, ConfigError, PlotFailed, generate, load, make_plot
from dscgen.mutator import Mutator

from .helpers import ink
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


def cfg_with(curves=(2, 5), place="legend", **values):
    cfg = load().only(["curve-count", "name-place", "name-text"]).set("curve-count", count=list(curves))
    cfg = cfg.set("name-place", place=[place])
    return cfg.set("name-text", **values) if values else cfg


def test_each_kind_of_name():
    words = load().words["substances"]
    for seed in range(6):
        names = {}
        for kind in ("letter", "number", "substance", "composition", "time"):
            s = make_plot(cfg_with((3, 6), kind=[kind], numbers=[5, 60]), seed)
            names[kind] = [c.name for c in s.curves]
        n = len(names["letter"])
        assert names["letter"] == list("abcdef"[:n]) and names["number"] == [str(i) for i in range(1, n + 1)]
        assert set(names["substance"]) <= set(words) and len(set(names["substance"])) == n
        parts = [re.fullmatch(r"(.+) (\d+) wt%", name).groups() for name in names["composition"]]
        assert len({w for w, _ in parts}) == 1 and parts[0][0] in words  # one substance, its shares
        times = [re.fullmatch(r"(\d+) min", name).group(1) for name in names["time"]]
        for numbers in ([int(v) for _, v in parts], [int(v) for v in times]):
            assert len(set(numbers)) == n and all(5 <= v <= 60 for v in numbers)


def test_drawn_names_are_the_new_names():
    for place in ("legend", "outside right", "start", "letters"):
        with probed(cfg_with((3, 4), place=place, kind=["composition", "time", "substance"])) as cfg:
            made = 0
            for seed in range(4):
                try:
                    s = make_plot(cfg, seed)
                except PlotFailed:  # names that cannot be kept apart in the frame (item 98)
                    continue
                made += 1
                drawn = sorted((n["owner"], n["text"]) for n in s.info["probe"]["names"]
                               if n["text"] not in {c.info.get("name-place", {}).get("letter", [None])[0]
                                                    for c in s.curves})
                assert drawn == [(c.index, c.name) for c in s.curves], (place, seed)
                assert [c.label for c in s.curves] == [c.name for c in s.curves]
            assert made >= 3


def test_letter_names_with_letters_at_the_curves_show_once():
    with probed(cfg_with((2, 4), place="letters", kind=["letter"])) as cfg:
        for seed in range(3):
            s = make_plot(cfg, seed)
            legend = sorted(n["text"] for n in s.info["probe"]["names"] if n["in_legend"])
            assert legend == sorted(c.name for c in s.curves) == list("abcd"[:len(s.curves)])


def test_the_label_column(tmp_path):
    cfg = cfg_with((2, 3), kind=["time"])
    out = generate(cfg, 6, 70, tmp_path / "set")
    for r in csv.DictReader(open(out / "labels.csv", encoding="utf-8")):
        assert re.fullmatch(r"\d+ min", r["label"])
        assert r["label"] == make_plot(cfg, int(r["seed"])).curves[int(r["curve"])].name
    # without item 98 the core's legend, when drawn, shows the new names too
    cfg = load().only(["curve-count", "name-text"]).set("curve-count", count=[3, 3]).set("name-text", kind=["number"])
    for seed in range(8):
        s = make_plot(cfg, seed)
        legend = s.curves[0].handle.axes.get_legend()
        names = [c.name for c in s.curves]
        assert [c.label for c in s.curves] == (names if s.layout["legend"] else ["", "", ""])
        assert legend is None or [t.get_text() for t in legend.get_texts()] == names


def test_too_many_curves_for_the_list_or_the_interval():
    small = cfg_with((4, 4), kind=["substance"]).update({"words": {"substances": ["PET", "PLA", "PP"]}})
    with pytest.raises(PlotFailed, match="4 curves need 4 different substances, the list has 3"):
        make_plot(small, 1)
    with pytest.raises(PlotFailed, match=r"numbers \[1, 3\] hold 3"):
        make_plot(cfg_with((4, 4), kind=["time"], numbers=[1, 3]), 1)
    text = small.set("name-text", numbers=[1, 3], kind=["substance", "time"]).check()
    assert "up to 4 curves, the substance list has 3 words" in text and "numbers [1, 3] hold 3 integers" in text
    assert make_plot(cfg_with((3, 3), kind=["time"], numbers=[1, 3]), 1).curves[2].name.endswith(" min")


def test_a_lone_curve_is_named_too():
    for seed in range(4):
        (c,) = make_plot(cfg_with((1, 1), kind=["time"]), seed).curves
        assert re.fullmatch(r"\d+ min", c.name) and c.label == c.name  # shown in its legend (item 98)


def test_points_are_on_the_drawn_lines():
    cfg = cfg_with((2, 4)).set("base", noise="low")
    assert sum(points_on_ink(make_plot(cfg, seed)) for seed in range(4)) >= 8


def test_limits():
    with pytest.raises(ConfigError, match="above 100, the limit for compositions"):
        cfg_with(numbers=[0, 101])
    cfg_with(kind=["time"], numbers=[0, 600])  # only compositions are limited to 100
    with pytest.raises(ConfigError, match="above 100"):
        cfg_with(kind=["time"], numbers=[0, 600]).set("name-text", kind=["time", "composition"])
    for bad in ([-1, 5], [5, 2], [1.5, 3]):
        with pytest.raises(ConfigError):
            cfg_with(numbers=bad)
    with pytest.raises(ConfigError, match="not among the options"):
        cfg_with(kind=["date"])
