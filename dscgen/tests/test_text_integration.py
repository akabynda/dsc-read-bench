"""Branch ownership and measured text layout, including final fonts, frames and per-axes directions."""
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.text import Text

from dscgen import PlotFailed, load, make_plot
from dscgen.draw import AxisLimits, event_plot_points
from dscgen.event_texts import chosen_events
from dscgen.mutators.event_arrow import texts_in_the_way
from dscgen.texts import (CORNERS, STACK_GAP_PT, Texts, free_corner, text_at_curve, text_beside_event,
                          text_in_corner)

from .helpers import reference


def canvas_scene():
    fig = Figure(figsize=(7, 5), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    scene = SimpleNamespace(axes={"main": ax}, spec=SimpleNamespace(
        corners_taken=set(), limits={"x": AxisLimits(), "y": AxisLimits()}))
    scene.texts = Texts(scene)
    return scene, fig, ax


def renderer(artist):
    fig = artist.figure
    if not hasattr(fig.canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    return fig.canvas.get_renderer()


def box_of(artist):
    """Independent measurement of the actual text and optional frame, without an annotation's arrow."""
    r = renderer(artist)
    if hasattr(artist, "update_positions"):
        artist.update_positions(r)
    patch = artist.get_bbox_patch()
    if patch is not None:
        artist.update_bbox_position_size(r)
        return patch.get_window_extent(r)
    return Text.get_window_extent(artist, r)


def overlaps(a, b):
    return a.x0 < b.x1 and b.x0 < a.x1 and a.y0 < b.y1 and b.y0 < a.y1


def line_for(scene, artist):
    i, j, branch = scene.texts.owner_detail(artist)
    line = scene.curves[i].lines[branch]
    return line, line.events[j]


def loop_config(*keys):
    return (load().only(["return-loop", *keys]).set("base", event="melting", noise="low", style="report")
            .set("return-loop", gap=1.5, shift=0.15))


def peak_line(branch=0, peak=5.0):
    T = np.array([0.0, peak, 10.0])
    y = np.array([0.0, 1.0, 0.0])
    ev = SimpleNamespace(index=0, is_step=False, truth={"onset_C": 0.0, "peak_C": peak},
                         profile=lambda t: np.interp(t, T, y))
    line = SimpleNamespace(index=0, branch=branch, axes_name="main", direction="heating", T=T, clean=y,
                           x=T, y=y, y_clean=y, y_map=lambda v: v)
    return line, ev


def test_branch_event_stacks_start_at_their_own_anchor():
    scene, fig, ax = canvas_scene()
    scene.units = SimpleNamespace(x=lambda v: v)
    a = text_beside_event(scene, *peak_line(0), "parent")
    b = text_beside_event(scene, *peak_line(1, 8.0), "branch")
    assert a.xyann == b.xyann == (0.0, 4.0)
    c = text_beside_event(scene, *peak_line(1, 8.0), "second branch label")
    assert c.xyann[1] > b.xyann[1]


def test_different_events_keep_apart_in_the_final_axes_box():
    scene, fig, ax = canvas_scene()
    scene.units = SimpleNamespace(x=lambda v: v)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    first = text_beside_event(scene, *peak_line(0, 5.0), "long event label")
    line, ev = peak_line(0, 5.1)
    ev.index = 1
    second = text_beside_event(scene, line, ev, "another long label")
    assert overlaps(box_of(first), box_of(second))
    fig.tight_layout()
    scene.texts.separate(fig)
    assert not overlaps(box_of(first), box_of(second))
    assert box_of(second).y0 >= box_of(first).y1


@pytest.mark.parametrize("axes_name", ["main", "right", "strip 0"])
def test_curve_names_follow_their_axes_actual_inversion(axes_name):
    scene, fig, ax = canvas_scene()
    if axes_name != "main":
        ax = fig.add_axes((0.2, 0.2, 0.5, 0.5))
        scene.axes[axes_name] = ax
    line, _ = peak_line()
    line.axes_name = axes_name
    ax.plot(line.x, line.y)
    ax.invert_xaxis()
    ax.invert_yaxis()
    name = text_at_curve(scene, line, "curve")
    assert name.get_ha() == "right" and name.get_va() == "top"
    assert name.xyann[1] < 0


def test_registry_retains_pair_owners_and_filters_branches_explicitly():
    scene, fig, ax = canvas_scene()
    a = scene.texts.add("event texts", ax.text(0.2, 0.3, "parent"), 2, 4)
    b = scene.texts.add("event texts", ax.text(0.7, 0.8, "return"), SimpleNamespace(index=2, branch=1), 4)
    assert scene.texts.owner(a) == scene.texts.owner(b) == (2, 4)
    assert scene.texts.owner_detail(a) == (2, 4, 0)
    assert scene.texts.owner_detail(b) == (2, 4, 1)
    assert scene.texts.artists("event texts", curve=2, event=4) == [a, b]
    assert scene.texts.artists("event texts", curve=2, event=4, branch=1) == [b]


def test_one_per_curve_samples_across_branches():
    parent, branch = SimpleNamespace(drawn_events=["p"]), SimpleNamespace(drawn_events=["b"])
    parent.lines = [parent, branch]
    scene = SimpleNamespace(curves=[parent])
    m = SimpleNamespace(rng=np.random.default_rng(42))
    assert chosen_events(scene, m, "all") == [(parent, "p"), (branch, "b")]
    draws = [chosen_events(scene, m, "one per curve") for _ in range(20)]
    assert all(len(d) == 1 for d in draws)
    assert {d[0][1] for d in draws} == {"p", "b"}


def test_arrow_finds_only_labels_on_the_selected_branch():
    scene, fig, ax = canvas_scene()
    parent, ev = peak_line()
    branch, _ = peak_line(1)
    a = scene.texts.add("event texts", ax.text(0.2, 0.8, "parent", va="bottom"), parent, ev)
    b = scene.texts.add("event texts", ax.text(0.2, 0.6, "branch", va="bottom"), branch, ev)
    assert texts_in_the_way(scene, parent, ev, (0, 1)) == [a]
    assert texts_in_the_way(scene, branch, ev, (0, 1)) == [b]


@pytest.mark.parametrize("corner", CORNERS)
def test_corner_stacking_measures_styled_multiline_frames(corner):
    scene, fig, ax = canvas_scene()
    a = text_in_corner(scene, "two\nlines", corner, fontsize=6, bbox=dict(boxstyle="square,pad=0.5"))
    b = text_in_corner(scene, "next", corner, fontsize=6, bbox=dict(boxstyle="square,pad=0.3"))
    scene.texts.style("corner texts", fontsize=22, fontweight="bold")
    scene.texts.apply_styles()
    fig.tight_layout()
    scene.texts.separate(fig)
    first, second = box_of(a), box_of(b)
    gap = STACK_GAP_PT * fig.dpi / 72
    assert not overlaps(first, second)
    if corner.startswith("upper"):
        assert second.y1 <= first.y0 - gap
    else:
        assert second.y0 >= first.y1 + gap
    before = [t.xyann for t in (a, b)]
    scene.texts.separate(fig)
    assert np.allclose([t.xyann for t in (a, b)], before)


def test_free_corner_counts_registered_event_texts_on_its_axes():
    scene, fig, ax = canvas_scene()
    scene.texts.add("event texts", ax.text(0.1, 0.9, "event", transform=ax.transAxes))
    other = fig.add_axes((0.7, 0.1, 0.2, 0.2))
    scene.axes["inset"] = other
    scene.texts.add("event texts", other.text(0.9, 0.9, "inset", transform=other.transAxes, ha="right"))
    rng = np.random.default_rng(5)
    assert "upper left" not in {free_corner(scene, rng) for _ in range(30)}
    assert "upper right" not in {free_corner(scene, rng, "inset") for _ in range(30)}


def test_separate_updates_positions_and_ignores_annotation_arrows():
    scene, fig, ax = canvas_scene()
    first = ax.annotate("first", (0.5, 0.1), xytext=(0, 100), textcoords="offset points", arrowprops={"arrowstyle": "->"})
    second = ax.annotate("second", (0.5, 0.1), xytext=(0, 200), textcoords="offset points", arrowprops={"arrowstyle": "->"})
    for t in (first, second):
        scene.texts.add("event texts", t)
        scene.texts.keep_apart("event texts", t, True)
    fig.canvas.draw()
    second.xyann = (0, 100)
    scene.texts.separate(fig)
    a, b = box_of(first), box_of(second)
    gap = STACK_GAP_PT * fig.dpi / 72
    assert b.y0 == pytest.approx(a.y1 + gap)
    assert second.xyann[1] < 130


def test_undrawn_event_annotations_do_not_displace_visible_text():
    scene, fig, ax = canvas_scene()
    hidden = ax.annotate("cut event", (0.5, 2), xytext=(0, -1.5 * ax.bbox.height * 72 / fig.dpi),
                         textcoords="offset points")
    visible = ax.annotate("visible", (0.5, 0.5), xytext=(0, 0), textcoords="offset points")
    for t in (hidden, visible):
        scene.texts.add("event texts", t)
        scene.texts.keep_apart("event texts", t, True)
    assert overlaps(box_of(hidden), box_of(visible))
    scene.texts.separate(fig)
    assert visible.xyann == (0, 0)


@pytest.mark.parametrize("corner", ["upper left", "lower right"])
def test_table_outer_frame_has_room_in_a_corner_stack(corner):
    scene, fig, ax = canvas_scene()
    before = text_in_corner(scene, "before", corner)
    rows = [[text_in_corner(scene, text, corner)] for text in ("header", "row")]
    after = text_in_corner(scene, "after", corner)
    scene.texts.corner_block(rows, pad_pt=6)
    scene.texts.separate(fig)
    from matplotlib.transforms import Bbox
    frame = Bbox.union([box_of(row[0]) for row in rows]).padded(6 * fig.dpi / 72)
    assert not overlaps(frame, box_of(before)) and not overlaps(frame, box_of(after))


@pytest.mark.parametrize("key", ["event-temperature", "event-heat", "event-word", "event-letter", "event-arrow"])
def test_event_mutators_annotate_both_loop_branches(key):
    cfg = loop_config(key)
    if key in ("event-temperature", "event-heat", "event-word", "event-arrow"):
        cfg = cfg.set(key, events="all")
    if key in ("event-temperature", "event-heat", "event-word"):
        cfg = cfg.set(key, rotation="horizontal")
    if key == "event-temperature":
        cfg = cfg.set(key, peak=["start"], decimals=2, unit="no")
    if key == "event-word":
        cfg = cfg.set(key, melting="Tm", crystallization="Tc")
    if key == "event-arrow":
        cfg = cfg.set(key, length=0.06, side="top")
    scene = make_plot(cfg, 4)
    assert all(key in ev.info for c in scene.curves for line in c.lines for ev in line.drawn_events)
    if key == "event-arrow":
        arrows = [a for a in scene.curves[0].handle.axes.texts if getattr(a, "arrow_patch", None) is not None
                  and not a.get_text()]
        assert len(arrows) == 2
        for line in scene.curves[0].lines:
            point = event_plot_points(scene, line, line.events[0])["peak"]
            assert any(a.xy == point for a in arrows)
        return
    texts = scene.texts.artists("event texts")
    assert {scene.texts.owner_detail(t) for t in texts} == {(0, 0, 0), (0, 0, 1)}
    for t in texts:
        line, ev = line_for(scene, t)
        if key == "event-temperature":
            assert t.get_text() == scene.number(scene.units.x(ev.truth["onset_C"]), 2)
            assert (ev.truth["onset_C"] > ev.truth["peak_C"]) == (line.direction == "cooling")
        elif key == "event-heat":
            n = scene.runs[key].values["decimals"][0]
            assert t.get_text() == f"{scene.number(ev.truth['dH'], n)} J/g"
        elif key == "event-word":
            assert t.get_text() == ("Tc" if line.direction == "cooling" else "Tm")
    if key == "event-letter":
        assert len({t.get_text() for t in texts}) == 2


@pytest.mark.parametrize("kind", ["start", "middle", "end"])
def test_step_temperatures_follow_each_branch_recording_order(kind):
    cfg = (loop_config("event-temperature").set("base", event="glass_transition")
           .set("event-temperature", events="all", step=kind, rotation="horizontal"))
    scene = make_plot(cfg, 4)
    for t in scene.texts.artists("event texts"):
        line, ev = line_for(scene, t)
        sign = {"start": -1, "middle": 0, "end": 1}[kind]
        sign *= 1 if line.direction == "heating" else -1
        expected = ev.truth["tg_C"] + sign * ev.p["width_K"] / 2
        assert ev.info["event-temperature"]["values_C"][0] == pytest.approx([expected], abs=0.02)


@pytest.mark.parametrize("axes_key", ["right-scale", "strips"])
def test_event_texts_follow_each_axes_inversion(axes_key):
    cfg = (load().only(["curve-count", axes_key, "y-sign", "event-word"])
           .set("base", event="melting", convention="exo_up", style="report")
           .set("curve-count", count=2).set("event-word", melting="Tm", events="all", rotation="horizontal"))
    if axes_key == "strips":
        cfg = cfg.set("strips", scales="own scales")
    scene = make_plot(cfg, 4)
    for t in scene.texts.artists("event texts"):
        line, ev = line_for(scene, t)
        points = event_plot_points(scene, line, ev)
        peak, onset = t.axes.transData.transform([points["peak"], points["onset"]])
        assert t.axes.yaxis_inverted()
        box = box_of(t)
        assert box.y0 > peak[1] if peak[1] > onset[1] else box.y1 < peak[1]


@pytest.mark.parametrize("seed", [0, 1, 4, 7])
def test_result_table_measures_full_rows_at_enlarged_fonts(seed):
    cfg = (load().only(["curve-count", "result-block", "font-size"])
           .set("base", event="melting", style="report").set("curve-count", count=3)
           .set("result-block", form="table", frame="yes").set("font-size", size=16))
    scene = make_plot(cfg, seed)
    cells = scene.texts.artists("corner texts")
    for i, a in enumerate(cells):
        for b in cells[i + 1:]:
            if a.get_text() and b.get_text():
                assert not overlaps(box_of(a), box_of(b))


def test_result_blocks_can_select_return_peak_truths():
    seen = set()
    for form in ("lines", "table"):
        for seed in range(4):
            scene = make_plot(loop_config("result-block").set("result-block", form=form,
                              numbers="onset, peak and area", decimals=2), seed)
            cells = scene.texts.artists("corner texts")
            owned = [t for t in cells if scene.texts.owner(t)[0] is not None]
            line, ev = line_for(scene, owned[0])
            seen.add((form, line.branch))
            assert all(line_for(scene, t) == (line, ev) for t in owned)
            values = {t.get_text() for t in owned}
            assert {scene.number(scene.units.x(ev.truth[k]), 2) for k in ("onset_C", "peak_C")} <= values
            assert scene.number(ev.truth["dH"], 2) in values
    assert seen == {(form, branch) for form in ("lines", "table") for branch in (0, 1)}


def test_impossible_event_labels_still_raise_plotfailed():
    cfg = (load().only(["event-word", "font-size"]).set("base", event="melting")
           .set("event-word", melting="melting", rotation="vertical").set("font-size", size=150))
    with pytest.raises(PlotFailed):
        make_plot(cfg, 4)


@pytest.mark.parametrize("seed", [1001, 1002, 1003])
def test_all_off_png_is_unchanged(seed, tmp_path):
    path = tmp_path / "reference.png"
    reference(seed, path)
    assert make_plot(load(), seed).output == path.read_bytes()
