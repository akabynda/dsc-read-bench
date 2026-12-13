"""Item 67, name-place."""
import contextlib
import csv
import io

import numpy as np
import pytest
from matplotlib.colors import to_hex, to_rgb
from matplotlib.text import Text
from PIL import Image

from dscgen import MUTATORS, ConfigError, PlotFailed, generate, load, make_plot
from dscgen.mutator import Mutator

from .helpers import ink
from .test_points import ink_near

PLACES = MUTATORS["name-place"].params["place"].options
AT_CURVES = ("start", "end", "above", "aside with a line", "letters")


def points_on_ink(s, r=2, share=0.5):
    """Every peak and Tg point has ink within r pixels, at least `share` of the ink of its curve's color. Returns how
    many points were checked."""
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
    boxes of the axes, the figure, the title and the legend; the drawn lines on the screen."""
    def keep(scene, fig, axes):
        fig.canvas.draw()  # lays the legend's texts out where they are drawn
        r = fig.canvas.get_renderer()
        legend = next((a.get_legend() for a in axes.values() if a.get_legend() is not None), None)
        in_legend = set() if legend is None else {id(t) for t in legend.findobj(Text)}
        names = [dict(text=a.get_text(), owner=scene.texts.owner(a)[0], box=tuple(Text.get_window_extent(a, r).extents),
                      color=to_hex(a.get_color()), in_legend=id(a) in in_legend, artist=a,
                      point=float(a.axes.transData.transform(a.xy)[1]) if hasattr(a, "xy") and a.axes else None)
                 for a in scene.texts.artists("curve names") if a.get_visible() and a.get_text()]
        lines = {c.index: axes[c.axes_name].transData.transform(np.column_stack([c.x, c.y])) for c in scene.curves}
        title = axes["main"].title
        scene.info["probe"] = dict(
            names=names, axes=tuple(axes["main"].bbox.extents), figure=tuple(fig.bbox.extents), dpi=fig.dpi,
            legend=None if legend is None else tuple(legend.get_window_extent(r).extents), lines=lines,
            handles=[] if legend is None else legend.legend_handles,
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


def cfg_with(curves=(3, 4), **values):
    cfg = load().only(["curve-count", "name-place"]).set("curve-count", count=list(curves))
    return cfg.set("name-place", **values) if values else cfg


def made(cfg, seeds):
    """The plots of these seeds that could be made, and how many were skipped by PlotFailed."""
    out, skipped = [], 0
    for seed in seeds:
        try:
            out.append(make_plot(cfg, seed))
        except PlotFailed:
            skipped += 1
    return out, skipped


def plots(place, seeds, curves=(3, 4)):
    with probed(cfg_with(curves, place=[place])) as cfg:
        return made(cfg, seeds)[0]


def inside(box, frame, tol=0.5):
    return frame[0] - tol <= box[0] and box[2] <= frame[2] + tol and frame[1] - tol <= box[1] and box[3] <= frame[3] + tol


def overlap(a, b, tol=0.5):
    return a[0] < b[2] - tol and b[0] < a[2] - tol and a[1] < b[3] - tol and b[1] < a[3] - tol


def apart(boxes):
    return not any(overlap(a, b) for i, a in enumerate(boxes) for b in boxes[i + 1:])


def in_order_and_near(names):
    """Names at one end stand in the screen order of their points, each within two of its heights of its point."""
    for n in names:
        box, point = n["box"], n["point"]
        assert max(box[1] - point, point - box[3], 0) <= 2 * (box[3] - box[1]) + 0.5, n["text"]
    for a in names:
        for b in names:
            if a["point"] < b["point"] - 1e-6:
                assert (a["box"][1] + a["box"][3]) / 2 < (b["box"][1] + b["box"][3]) / 2, (a["text"], b["text"])


def test_legend_and_none():
    for s in plots("legend", range(6), curves=(1, 4)):
        p = s.info["probe"]
        assert p["legend"] is not None and s.layout["legend"]
        assert [(n["text"], n["owner"]) for n in p["names"]] == [(c.name, c.index) for c in s.curves]
        assert all(n["in_legend"] for n in p["names"]) and [c.label for c in s.curves] == [c.name for c in s.curves]
        assert s.layout["corner"] in s.spec.corners_taken
    for s in plots("none", range(6)):
        p = s.info["probe"]
        assert p["legend"] is None and p["names"] == [] and not s.layout["legend"]
        assert all(c.label == "" for c in s.curves) and not s.spec.corners_taken


def test_a_lone_curve_is_named_in_a_format_of_the_core():
    names = set()
    for seed in range(12):
        s = make_plot(cfg_with((1, 1), place=["legend"]), seed)
        (c,) = s.curves
        assert c.name in ("Curve 1", "Sample A", "1") and c.label == c.name
        assert [t.get_text() for t in c.handle.axes.get_legend().get_texts()] == [c.name]
        names.add(c.name)
    assert len(names) == 3


def test_names_at_the_start_or_the_end():
    for place in ("start", "end"):
        for s in plots(place, range(10), curves=(3, 12)):
            p = s.info["probe"]
            in_order_and_near(p["names"])  # one end each: all on the left (start) or on the right (end)
            assert p["legend"] is None and sorted((n["text"], n["owner"]) for n in p["names"]) == \
                sorted((c.name, c.index) for c in s.curves)
            for n in p["names"]:
                line = p["lines"][n["owner"]]
                x = line[0, 0] if place == "start" else line[-1, 0]  # heating: the start is on the left
                assert abs((n["box"][0] if place == "start" else n["box"][2]) - x) < 1, (place, s.seed)
                assert inside(n["box"], p["axes"]) and n["color"] == "#000000"
            assert apart([n["box"] for n in p["names"]])  # names of different curves kept apart


def test_names_above_their_curves():
    above = 0
    for s in plots("above", range(10)):
        p = s.info["probe"]
        shares = sorted(c.info["name-place"]["share"][0] for c in s.curves)
        assert np.allclose(shares, np.arange(1, len(s.curves) + 1) / (len(s.curves) + 1))  # spread along x
        assert apart([n["box"] for n in p["names"]])
        for n in p["names"]:
            box, line = n["box"], p["lines"][n["owner"]]
            under = line[(line[:, 0] >= box[0]) & (line[:, 0] <= box[2]) & np.isfinite(line[:, 1])]
            assert inside(box, p["axes"])
            if box[1] >= under[:, 1].max() - 0.5:  # above the line under it
                above += 1
            else:  # under it: no room above in the frame when it was placed
                assert box[3] <= under[:, 1].min() + 0.5 and n["artist"].get_va() == "top"
    assert above > 20


def test_names_outside_right_do_not_overlap_and_the_title_fits():
    for s in plots("outside right", range(8), curves=(4, 8)):
        p = s.info["probe"]
        boxes = [n["box"] for n in p["names"]]
        assert len(boxes) == len(s.curves) and apart(boxes)
        assert all(b[0] > p["axes"][2] and inside(b, p["figure"]) for b in boxes)
        assert inside(p["title"], p["figure"])
        for n in p["names"]:  # anchored at the right end of the noise-free curve
            assert n["artist"].xy[1] == s.curves[n["owner"]].y_clean[-1]
        ax = s.curves[0].handle.axes
        anchors = [ax.transData.transform((0, n["artist"].xy[1]))[1] for n in p["names"]]
        middles = [(b[1] + b[3]) / 2 for b in boxes]
        for i, j in ((i, j) for i in range(len(boxes)) for j in range(len(boxes)) if anchors[i] < anchors[j] - 1e-6):
            assert middles[i] < middles[j]  # in the order of the curves' ends on the screen


def _long_names(scene, m):
    """Names as long as item 69 makes them."""
    for c in scene.curves:
        c.name = f"{c.name}, Tm = {150 + 3.3 * c.index:.1f} °C"


def test_long_names_outside_right_keep_the_title_in_the_figure():
    long = Mutator(9908, "test-long-names", "layout", {}, _long_names)
    with probed(cfg_with((10, 15), place=["outside right"]), long) as cfg:
        plots_made, skipped = made(cfg, range(10))
    assert len(plots_made) >= 7
    for s in plots_made:
        p = s.info["probe"]
        assert inside(p["title"], p["figure"]) and all(inside(n["box"], p["figure"]) for n in p["names"])


def test_names_aside_with_a_line():
    for s in plots("aside with a line", range(8)):
        p = s.info["probe"]
        assert apart([n["box"] for n in p["names"]])
        for n in p["names"]:
            a, c = n["artist"], s.curves[n["owner"]]
            assert inside(n["box"], p["axes"])
            (line,) = [t for t in c.handle.axes.texts if t is not a and not t.get_text() and t.xy == a.xy]
            assert line.arrow_patch is not None and line.xyann == a.xyann  # from the name's corner to the curve
            x, y = a.xy
            assert y == pytest.approx(np.interp(x, c.x, c.y_clean))  # the line ends on the curve
            px, py = c.handle.axes.transData.transform((x, y))
            box = n["box"]
            assert not (box[0] <= px <= box[2] and box[1] <= py <= box[3])  # the name stands off the curve


def test_letters_at_the_curves_and_in_the_legend():
    for s in plots("letters", range(8), curves=(3, 10)):
        p = s.info["probe"]
        letters = {c.index: c.info["name-place"]["letter"][0] for c in s.curves}
        assert list(letters.values()) == list("abcdefghij")[:len(s.curves)]
        legend = [n for n in p["names"] if n["in_legend"]]
        at_curves = [n for n in p["names"] if not n["in_legend"]]
        assert sorted((n["text"], n["owner"]) for n in legend) == sorted(
            [(c.name, c.index) for c in s.curves] + [(letters[c.index], c.index) for c in s.curves])
        assert sorted((n["owner"], n["text"]) for n in at_curves) == sorted(letters.items())
        assert p["handles"] and all(n["color"] == "#000000" for n in p["names"])
        assert apart([n["box"] for n in at_curves])
        middle = (p["axes"][0] + p["axes"][2]) / 2
        for left in (True, False):  # the letters at each end of the screen
            in_order_and_near([n for n in at_curves if ((n["box"][0] + n["box"][2]) / 2 < middle) == left])
        for n in at_curves:
            end = s.curves[n["owner"]].info["name-place"]["end"][0]
            line = p["lines"][n["owner"]]
            x = line[0, 0] if end == "start" else line[-1, 0]
            assert abs((n["box"][0] if end == "start" else n["box"][2]) - x) < 1


def _letter_names(scene, m):
    """Letters as names, as item 68 gives them."""
    for c in scene.curves:
        c.name = "abcd"[c.index]


def test_letters_that_are_the_names_show_once():
    with probed(cfg_with((2, 4), place=["letters"]), Mutator(9909, "test-letters", "layout", {}, _letter_names)) as cfg:
        for seed in range(4):
            s = make_plot(cfg, seed)
            legend = [n["text"] for n in s.info["probe"]["names"] if n["in_legend"]]
            assert sorted(legend) == sorted(c.name for c in s.curves) == list("abcd"[:len(s.curves)])


def _big_names(scene, m):
    scene.texts.style("curve names", fontsize=24)


def test_names_that_cannot_be_kept_apart_inside_the_frame_fail_the_plot():
    big = Mutator(9907, "test-big-names", "draw", {}, _big_names)
    cfg = cfg_with((15, 15), place=["start"]).set("curve-spacing", on=True, distance=[0, 0], anchor=["left end"])
    with probed(cfg, big) as cfg:
        with pytest.raises(PlotFailed, match="curve names"):
            make_plot(cfg, 1)


def test_how_often_names_cannot_be_placed():
    # with up to 15 curves some plots cannot keep their names apart inside the frame, or near their points at an end
    # (measured on 30 plots: start 4, end 6, letters 1, above and aside 0); they are skipped, not drawn
    for place in AT_CURVES:
        _, skipped = made(cfg_with((1, 15), place=[place]), range(20))
        assert skipped <= 6, (place, skipped)


def test_label_columns(tmp_path):
    out = generate(cfg_with((1, 3)), 24, 30, tmp_path / "set")
    rows = list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))
    seen = set()
    for seed in {int(r["seed"]) for r in rows}:
        s = make_plot(cfg_with((1, 3)), seed)
        (place,) = s.runs["name-place"].values["place"]
        seen.add(place)
        for r in (r for r in rows if int(r["seed"]) == seed):
            c = s.curves[int(r["curve"])]
            assert r["label"] == ("" if place == "none" else c.name) and c.name
            assert r["legend"] == str(place in ("legend", "letters"))
    assert len(seen) >= 6


def test_points_are_on_the_drawn_lines():
    cfg = cfg_with((2, 4)).set("base", noise="low")
    assert sum(points_on_ink(s) for s in made(cfg, range(8))[0]) >= 12


def test_warns_of_skips_with_many_curves_and_names_at_the_ends():
    cfg = cfg_with((1, 15))
    text = cfg.check()
    (warning,) = [line for line in text.splitlines() if "WARNING:" in line]
    assert "curve-count allows 1 to 15 curves" in warning and "names at the curve ends (start, end, letters)" in warning
    assert "near their points" in warning and "PlotFailed" in warning and "check(sample=..., first_seed=...)" in warning
    assert "measured for start" not in warning and "skipped" not in warning
    end = cfg.set("curve-count", count=9, p=0.5).set("name-place", place=["legend", "end", "above"], p=0.25)
    assert "curve-count allows 9 curves" in end.check() and "names at the curve ends (end)" in end.check()
    for quiet in (cfg_with((1, 8)), cfg.set("name-place", place=["legend", "above", "aside with a line"]),
                  cfg.set("curve-count", on=False), cfg.set("curve-count", p=0), cfg.set("name-place", p=0)):
        assert "names at the curve ends" not in quiet.check()


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        cfg_with(place=["inside"])
    assert set(PLACES) == {"legend", "none", "start", "end", "above", "outside right", "aside with a line", "letters"}
