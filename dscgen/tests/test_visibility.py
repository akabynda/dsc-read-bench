"""Foreground visibility follows actual paint above the point's own recording."""
from types import SimpleNamespace

import numpy as np
import pytest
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


@pytest.mark.parametrize("order,opacity,answer", [(1, 1, False), (3, .8, False), (3, 1, True)])
def test_alpha_and_paint_order(order, opacity, answer):
    fig, ax, scene = chart()
    ax.add_patch(Rectangle((120, 80), 60, 40, facecolor="white", alpha=opacity, zorder=order))
    visibility.foreground([scene], fig, (300, 200))
    assert scene.points["occluded"]["peak", 0, 0] is answer
    assert "draw" not in vars(ax.lines[0])


def test_lines_sharing_a_pixel_are_measured_separately():
    fig, _, scene = chart(2)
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
    assert scene.points["occluded"] == {("peak", 0, 0): False, ("peak", 1, 0): True}
    ax.add_patch(Rectangle((120, 80), 60, 40, zorder=5))
    visibility.foreground([scene], fig, (300, 200))
    assert scene.points["occluded"]["peak", 0, 0]


@pytest.mark.parametrize("opacity,answer", [(0., False), (.65, False), (1., True)])
def test_legend_blank_interior_and_opaque_letters(opacity, answer):
    fig, ax, scene = chart()
    legend = ax.legend(loc="center", framealpha=opacity, borderpad=2)
    renderer = visibility.RendererAgg(300, 200, 100)
    legend.draw(renderer)
    box = legend.get_frame().get_window_extent(renderer)
    # Select a pixel in the frame's empty padding and one fully inked glyph pixel.
    ink = np.asarray(renderer.buffer_rgba())
    y, x = np.argwhere((ink[:, :, 3] == 255) & (ink[:, :, :3].max(axis=2) == 0))[0]
    scene.points.update(names=[("peak", 0, 0), ("end", 0, 0)], xy=[(box.x0+8, 100), (x+.5, y+.5)])
    visibility.foreground([scene], fig, (300, 200))
    assert scene.points["occluded"]["peak", 0, 0] is answer
    assert scene.points["occluded"]["end", 0, 0]


def test_inset_patch_and_transparent_twin():
    fig, ax, scene = chart()
    twin = ax.twinx()
    assert not twin.patch.get_visible()
    visibility.foreground([scene], fig, (300, 200))
    assert not scene.points["occluded"]["peak", 0, 0]
    fig.add_axes([.4, .4, .2, .2])
    visibility.foreground([scene], fig, (300, 200))
    assert scene.points["occluded"]["peak", 0, 0]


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
            assert pt["occluded"] == r[key+"_occluded"]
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


def test_speck_at_final_pixel_and_later_crop_keep_truth():
    s = make_plot(load().set("base", event="melting"), 3)
    x, y = s.image.xy[s.points["names"].index(("peak", 0, 0))]
    draws = iter(([int(x)], [int(y)], [20]))
    specks.apply(s, SimpleNamespace(draw=lambda _: 1, rng=SimpleNamespace(integers=lambda *args: next(draws))))
    s.image.crop((int(x)+1, 0, *s.image.size))
    r, = rows(s, "x.png", columns(MUTATORS))
    assert r["peak_occluded"] and r["peak_hidden"] and r["peak_x"] < 0
    assert r["start_hidden"] and r["start_C"] is not None
