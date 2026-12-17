"""Only solid plot backgrounds above the point's own recording hide it."""
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from dscgen import MUTATORS, load, make_plot
from dscgen import visibility
from dscgen.labels import columns, record, rows
from dscgen.mutators import specks


def chart(n=1):
    fig = Figure(figsize=(3, 2), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 300), ylim=(0, 200))
    lines = []
    for i in range(n):
        handle, = ax.plot([20, 280], [100, 100], lw=4, zorder=2+i, label="A")
        lines.append(SimpleNamespace(index=i, branch=0, handle=handle, drawn_events=[SimpleNamespace()]))
    points = dict(names=[("peak", i, 0) for i in range(n)], xy=np.full((n, 2), (150., 100.)))
    scene = SimpleNamespace(points=points, curves=[SimpleNamespace(lines=lines)])
    return fig, ax, scene


@pytest.mark.parametrize("order,opacity,answer", [(1, 1, False), (3, .8, False), (3, .9999, False), (3, 1, True)])
def test_alpha_and_paint_order(order, opacity, answer):
    fig, ax, scene = chart()
    block = ax.add_patch(Rectangle((120, 80), 60, 40, facecolor="white", alpha=opacity, zorder=order,
                                   gid="dscgen-opaque-block"))
    visibility.foreground([scene], fig, (300, 200))
    assert scene.points["occluded"]["peak", 0, 0] is answer
    assert "draw" not in vars(ax.lines[0]) and "draw" not in vars(block)


def test_lines_sharing_a_pixel_are_measured_separately():
    fig, ax, scene = chart(2)
    visibility.foreground([scene], fig, (300, 200))
    assert scene.points["occluded"] == {("peak", 0, 0): False, ("peak", 1, 0): False}
    ax.add_patch(Rectangle((120, 80), 60, 40, zorder=2.5, gid="dscgen-opaque-block"))
    visibility.foreground([scene], fig, (300, 200))
    assert scene.points["occluded"] == {("peak", 0, 0): True, ("peak", 1, 0): False}


@pytest.mark.parametrize("event", ["melting", "crystallization"])
def test_own_marker_is_evidence_for_peak_and_later_cover_still_hides_it(event):
    s = make_plot(load().only(["top-mark"]).set("base", event=event).set("top-mark", mark="plus"), 3)
    assert s.curves[0].drawn_events[0].top_marker.get_visible()
    assert not rows(s, "x.png", columns(MUTATORS))[0]["peak_hidden"]
    fig, ax, scene = chart(2)
    marker, = ax.plot([150], [100], marker="+", mew=3, zorder=4)
    scene.curves[0].lines[0].drawn_events[0].top_marker = marker
    visibility.foreground([scene], fig, (300, 200))
    assert scene.points["occluded"] == {("peak", 0, 0): False, ("peak", 1, 0): False}
    ax.add_patch(Rectangle((120, 80), 60, 40, zorder=5, gid="dscgen-opaque-block"))
    visibility.foreground([scene], fig, (300, 200))
    assert scene.points["occluded"]["peak", 0, 0]


def test_text_and_its_backing_symbols_and_strokes_are_not_blocks():
    fig, ax, scene = chart()
    ax.text(150, 100, "A", va="center", ha="center", bbox={"facecolor": "white"}, zorder=4)
    ax.add_patch(Rectangle((148, 98), 4, 4, facecolor="black", zorder=5))
    ax.annotate("", (200, 100), (100, 100), arrowprops={"arrowstyle": "->", "lw": 3}, zorder=6)
    ax.axvline(150, linewidth=4, zorder=7)
    ax.add_patch(Rectangle((150, 50), 90, 100, fill=False, lw=4, hatch="///", zorder=8))
    visibility.foreground([scene], fig, (300, 200))
    assert not scene.points["occluded"]["peak", 0, 0]


@pytest.mark.parametrize("opacity,answer", [(0., False), (.65, False), (1., True)])
def test_legend_blank_interior_and_opaque_letters(opacity, answer):
    fig, ax, scene = chart()
    legend = ax.legend(loc="center", framealpha=opacity, borderpad=2)
    renderer = RendererAgg(300, 200, 100)
    legend.draw(renderer)
    box = legend.get_frame().get_window_extent(renderer)
    # Select a pixel in the frame's empty padding and one fully inked glyph pixel.
    ink = np.asarray(renderer.buffer_rgba())
    y, x = np.argwhere((ink[:, :, 3] == 255) & (ink[:, :, :3].max(axis=2) == 0))[0]
    scene.points.update(names=[("peak", 0, 0), ("end", 0, 0)], xy=[(box.x0+8, 100), (x+.5, y+.5)])
    visibility.foreground([scene], fig, (300, 200))
    assert scene.points["occluded"]["peak", 0, 0] is answer
    assert scene.points["occluded"]["end", 0, 0] is answer


def test_only_legend_fill_counts_including_rounded_corners():
    fig, ax, scene = chart()
    legend = ax.legend(loc="center", framealpha=1, edgecolor="black", borderpad=2)
    frame = legend.get_frame()
    frame.set_boxstyle("round,pad=0,rounding_size=1")
    frame.set_linewidth(12)
    renderer = RendererAgg(300, 200, 100)
    legend.draw(renderer)
    box = frame.get_window_extent(renderer)
    scene.points.update(names=[("peak", 0, 0), ("end", 0, 0), ("start", 0, 0)],
                        xy=[(box.x0+1, 200-box.y1+1), (box.x0-2, 100), (box.x0+2, 100)])
    visibility.foreground([scene], fig, (300, 200))
    assert scene.points["occluded"] == {("peak", 0, 0): False, ("end", 0, 0): False, ("start", 0, 0): True}
    assert frame.get_linewidth() == 12


def test_inset_patch_and_transparent_twin():
    fig, ax, scene = chart()
    twin = ax.twinx()
    assert not twin.patch.get_visible()
    visibility.foreground([scene], fig, (300, 200))
    assert not scene.points["occluded"]["peak", 0, 0]
    fig.add_axes([.4, .4, .2, .2])
    visibility.foreground([scene], fig, (300, 200))
    assert scene.points["occluded"]["peak", 0, 0]


def test_translucent_layers_produce_no_opaque_block_even_if_combined_alpha_rounds_up():
    fig, ax, scene = chart()
    for z in range(3, 7):
        ax.add_patch(Rectangle((120, 80), 60, 40, alpha=.9, zorder=z, gid="dscgen-opaque-block"))
    inset = ax.inset_axes([.4, .4, .2, .2], zorder=7)
    inset.patch.set_alpha(.9)
    inset.axhline(.5, lw=4)
    visibility.foreground([scene], fig, (300, 200))
    assert not scene.points["occluded"]["peak", 0, 0]


def test_nested_zoom_fragment_uses_only_its_clipped_fill():
    fig, ax, scene = chart()
    child = ax.inset_axes([.25, .25, .5, .5])
    child.axis("off")
    inset = child.inset_axes([.1, .1, .8, .8])
    inset.axis("off")
    patch = inset.add_patch(Rectangle((0, 0), 1, 1, transform=inset.transAxes, facecolor="white", lw=6))
    patch.set_clip_path(Rectangle((0, 0), .5, 1, transform=inset.transAxes))
    scene.points.update(names=[("peak", 0, 0), ("start", 0, 0)], xy=[(120, 100), (180, 100)])
    visibility.foreground([scene], fig, (300, 200))
    assert scene.points["occluded"] == {("peak", 0, 0): True, ("start", 0, 0): False}


def test_rotated_multibranch_exports_match_without_changing_raster(monkeypatch):
    cfg = (load().only(["panels", "return-loop", "line-breaks", "rotation", "specks"])
           .set("panels", rows=1, cols=2).set("line-breaks", number=2, length=.35))
    s = make_plot(cfg, 3)
    rec = record(s, "x.png")
    table = rows(s, "x.png", columns(MUTATORS))
    assert len(table) == 4
    assert any(r["start_in_break"] or r["end_in_break"] for r in table)
    for r in table:
        panel = [rec, *rec["panels"]][r["panel"]]
        c = panel["curves"][r["curve"]]
        line = [c, *c["branches"]][r["branch"]]
        points = line["events"][r["event_index"]]["reference"]["points"]
        for key, pt in points.items():
            if pt is None:
                assert r[key+"_hidden"] is None
                continue
            assert pt["hidden"] == r[key+"_hidden"]
            assert "occluded" not in pt and key+"_occluded" not in r
            if pt["in_break"]:
                assert pt["hidden"]
            if pt["xy_px"] is not None:
                name = f"{key}_{r['curve']}_{r['event_number']}" + (f"_{r['branch']}" if r["branch"] else "")
                p = next(p for p in panel["points"] if p["name"] == name)
                assert p["hidden"] == pt["hidden"]
        for side in ("left", "right"):
            role = r[side+"_recording_role"]
            if role:
                assert r[side+"_hidden"] == r[role+"_hidden"]
    monkeypatch.setattr(visibility, "foreground", lambda scenes, *_: [s.points.update(occluded={}) for s in scenes])
    assert make_plot(cfg, 3).output == s.output


def test_speck_at_final_pixel_is_ignored_but_later_crop_hides_the_peak():
    s = make_plot(load().set("base", event="melting"), 3)
    x, y = s.image.xy[s.points["names"].index(("peak", 0, 0))]
    draws = iter(([int(x)], [int(y)], [20]))
    specks.apply(s, SimpleNamespace(draw=lambda _: 1, rng=SimpleNamespace(integers=lambda *args: next(draws))))
    assert not s.points["occluded"]["peak", 0, 0]
    s.image.crop((int(x)+1, 0, *s.image.size))
    r, = rows(s, "x.png", columns(MUTATORS))
    assert r["peak_hidden"] and r["peak_x"] < 0
    assert r["start_hidden"] and r["start_C"] is not None
