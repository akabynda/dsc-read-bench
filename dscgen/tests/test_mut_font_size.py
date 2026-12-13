"""Item 110, font-size."""
import contextlib

import pytest

from dscgen import MUTATORS, ConfigError, PlotFailed, load, make_plot
from dscgen.mutator import Mutator
from dscgen.texts import text_beside_event, text_in_corner


@contextlib.contextmanager
def probed(cfg):
    """cfg with a test mutator that puts a corner text, an "other" text and an event text on the plot and notes, at
    draw_final after the others' hooks, the font sizes of the texts of each group and the title's box."""
    def place(scene, fig, axes):
        text_in_corner(scene, "corner", "upper left")
        text_in_corner(scene, "other", "lower right", group="other")
        c = scene.curves[0]
        if c.drawn_events:
            text_beside_event(scene, c, c.drawn_events[0], "event")

    def read(scene, fig, axes):
        sizes = lambda g: {a.get_fontsize() for a in scene.texts.artists(g) if a.get_text()}
        scene.info["sizes"] = {g: sizes(g) for g in ("axis labels", "tick numbers", "curve names", "title",
                                                     "corner texts", "event texts", "other")}
        scene.info["title_box"] = [box for _, box in scene.texts.boxes("title", fig)]
        renderer = fig.canvas.get_renderer()
        scene.info["tight"] = (tuple(fig.get_tightbbox(renderer).extents), tuple(fig.get_size_inches()))
        legend = axes["main"].get_legend()
        scene.info["legend"] = None if legend is None else (legend.get_window_extent(renderer).height,
                                                            axes["main"].get_window_extent(renderer).height)
        scene.info["lines"] = scene.title_text.count("\n") + 1

    def apply(scene, m):
        scene.on("draw_labels", place)
        scene.on("draw_final", read)
    probe = Mutator(9145, "probe-font-size", "draw", {}, apply)
    MUTATORS[probe.key] = probe
    try:
        yield cfg.update({"mutators": {probe.key: {"on": True, "p": 1}}})
    finally:
        MUTATORS.pop(probe.key, None)


def cfg_with(size, curves=None):
    cfg = load().only(["font-size"] + (["curve-count"] if curves else [])).set("font-size", size=size)
    return cfg.set("curve-count", count=[curves, curves]) if curves else cfg


def test_each_kind_of_text_has_its_own_size_from_the_interval():
    with probed(cfg_with([6, 16], curves=3)) as cfg:
        seen_names = False
        for seed in range(8):
            s = make_plot(cfg, seed)
            axis, ticks, names, title, other = s.runs["font-size"].values["size"]
            assert all(6 <= v <= 16 for v in (axis, ticks, names, title, other)) and len(
                {axis, ticks, names, title, other}) == 5
            sizes = s.info["sizes"]
            assert sizes["axis labels"] == {axis} and sizes["tick numbers"] == {ticks} and sizes["title"] == {title}
            assert sizes["corner texts"] == sizes["event texts"] == sizes["other"] == {other}
            if s.layout["legend"]:
                seen_names = True
                assert sizes["curve names"] == {names}
            else:
                assert sizes["curve names"] == set()
        assert seen_names


def test_one_size_for_all_kinds_is_the_base_plot_when_the_base_uses_it():
    """The base prints 10 pt everywhere on a single curve, so 10 for every kind changes nothing."""
    for seed in range(4):
        assert make_plot(cfg_with([10, 10]), seed).output == make_plot(load(), seed).output


def test_the_legend_takes_the_size_of_the_names():
    with probed(cfg_with([12, 12], curves=3)) as cfg:
        for seed in range(6):
            s = make_plot(cfg, seed)
            if s.layout["legend"]:
                assert s.info["sizes"]["curve names"] == {12.0}
                return
    pytest.fail("no plot had a legend")


def test_a_long_title_wraps_at_the_size_it_is_printed_in():
    """With several curves the title wraps into lines at most 0.85 of the figure wide, measured at its own size: one
    line at 6 pt, several at 16 pt, and it stays inside the figure."""
    for size in (6, 16):
        with probed(cfg_with([size, size], curves=5).set("base", style=["plain"])) as cfg:
            for seed in range(4):
                s = make_plot(cfg, seed)
                (box,) = s.info["title_box"]
                assert 0 <= box[0] and box[2] <= 1 and box[2] - box[0] <= 0.85 + 1e-3, (size, seed, box)
                assert (s.info["lines"] == 1) if size == 6 else (s.info["lines"] >= 2), (size, seed)


def test_limits():
    with pytest.raises(ConfigError, match="below the limit"):
        cfg_with([0, 10])
    with pytest.raises(ConfigError, match="A = 12 > B = 8"):
        cfg_with([12, 8])
    with pytest.raises(ConfigError, match="not a finite number"):
        cfg_with([float("nan"), 8])


def test_plots_whose_drawing_does_not_fit_are_skipped():
    """16 pt with 15 curves: the legend outgrows its axes or the drawing leaves the figure in some plots; those raise
    PlotFailed, and every plot that is made fits."""
    made = failed = 0
    with probed(cfg_with([16, 16], curves=15)) as cfg:
        for seed in range(14):
            try:
                s = make_plot(cfg, seed)
            except PlotFailed as e:
                failed += 1
                assert "leaves the figure" in str(e) or "taller than the axes" in str(e)
                continue
            made += 1
            (x0, y0, x1, y1), (w, h) = s.info["tight"]
            assert x0 >= -0.02 and y0 >= -0.02 and x1 <= w + 0.02 and y1 <= h + 0.02
            if s.info["legend"]:
                assert s.info["legend"][0] <= s.info["legend"][1]
    assert made >= 3 and failed >= 3


def test_plots_with_a_single_curve_always_fit():
    with probed(cfg_with([6, 16])) as cfg:
        for seed in range(12):
            make_plot(cfg, seed)


def test_warning_for_large_sizes_with_many_curves():
    assert "legend may not fit" in cfg_with([6, 16], curves=15).check()
    assert "legend may not fit" not in cfg_with([6, 12], curves=15).check()
    assert "legend may not fit" not in cfg_with([6, 16], curves=5).check()
    assert "legend may not fit" not in cfg_with([6, 16]).check()
