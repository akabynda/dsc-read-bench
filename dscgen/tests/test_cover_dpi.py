"""Compare saved covers with artists on the final PNG draw, before savefig restores the layout DPI."""
from copy import deepcopy

import matplotlib as mpl
import numpy as np
import pytest

from dscgen import MUTATORS, draw, labels, load, make_plot
from dscgen.generate import target_record

from .helpers import with_test_mutators


def observe_export(monkeypatch, measure):
    finish = draw._finish
    saved = []

    def observe(scenes, fig, dpi):
        def capture(event):
            if event.canvas.is_saving():  # a preliminary layout draw may also fire
                saved[:] = [measure(s, event.renderer) for s in scenes]

        cid = fig.canvas.mpl_connect("draw_event", capture)
        try:
            return finish(scenes, fig, dpi)
        finally:
            fig.canvas.mpl_disconnect(cid)

    monkeypatch.setattr(draw, "_finish", observe)
    return saved


def test_text_just_below_onset_keeps_the_readable_boundary(monkeypatch):
    def measure(scene, renderer):
        word, = scene.texts.artists("event texts", curve=0, event=2)
        assert word.get_text() == "crystallization"
        return word.get_window_extent(renderer).frozen()

    saved = observe_export(monkeypatch, measure)
    scene = make_plot(load().only(["event-number", "curve-count", "event-word"]), 94)
    box, = saved
    rows = labels.rows(scene, "x.png", labels.columns(MUTATORS))
    row, = [r for r in rows if (r["curve"], r["event_number"]) == (7, 3)]
    x, y = row["left_x"], row["left_y"]
    # Scaling the layout box puts its top half a pixel too high, across this onset.
    assert box.x0 < x < box.x1 and 0 < scene.image.size[1] - box.y1 - y < 1
    assert row["onset_covered"] == row["left_covered"] == 0
    event, = [e for e in labels.record(scene, "x.png")["curves"][7]["events"] if e["event_number"] == 3]
    assert event["reference"]["points"]["start"]["covered"] is False
    assert row["left_C"] == event["truth"]["onset_C"]
    assert row["left_use"] and row["left_C_use"] and not row["dH_use"]
    assert event["masks"]["dH"]["reason"] == "ambiguous_mass"
    panel, = target_record("x.png", rows)["panels"]
    target, = [e for c in panel["curves"] for b in c["branches"] for e in b["events"]
               if e.get("peak_C") == row["peak_C"]]
    assert target["left"] == (x, y) and target["left_C"] == row["left_C"] and "dH" not in target


def test_fractional_canvas_inverted_axes_and_rotated_covers(monkeypatch):
    def measure(scene, renderer):
        legend = scene.axes["main"].get_legend()
        text, = scene.texts.artists("other")
        return (legend.get_frame().get_bbox().frozen(), scene.axes["inset"].get_tightbbox(renderer).frozen(),
                text.get_bbox_patch().get_window_extent(renderer).frozen())

    saved = observe_export(monkeypatch, measure)
    with with_test_mutators() as cfg:
        cfg = (cfg.only(["test-probe", "test-invert-x", "y-sign", "rotation", "name-place", "inset",
                         "text-backing", "test-cover"]).set("base", event="melting").set("rotation", angle=4)
               .set("inset", arrow="no").set("name-place", place="legend").set("text-backing", density=.5))
        scene = make_plot(cfg, 3)
        boxes, = saved
        assert scene.geometry["size"] == [1050, 675]  # 1050.99 by 675.99 before truncation
        points = labels.final_points(scene)
        angle = np.radians(4 if scene.runs["rotation"].values["direction"][0] == "counterclockwise" else -4)
        c, s = np.cos(angle), np.sin(angle)
        for i, b in enumerate(boxes):
            corners = np.array([[b.x0, 675 - b.y1], [b.x1, 675 - b.y1], [b.x1, 675 - b.y0], [b.x0, 675 - b.y0]])
            expected = (corners - [525, 337.5]) @ [[c, -s], [s, c]] + np.array(scene.image.size) / 2
            actual = [points["cover_" + side, i][:2] for side in ("tl", "tr", "br", "bl")]
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)
        states = deepcopy([r.rng.bit_generator.state for r in scene.runs.values()])
        row, = labels.rows(scene, "x.png", labels.columns(MUTATORS))
        assert states == [r.rng.bit_generator.state for r in scene.runs.values()]
        assert scene._visibility_repeated
        assert row["peak_covered"] == 1 and row["peak_reason"] == "cover_at_target"
        assert row["left_recording_role"] == "end" and row["right_recording_role"] == "start"
        target, = target_record("x.png", [row])["panels"][0]["curves"][0]["branches"][0]["events"]
        assert set(target) == {"left", "left_C", "right", "right_C"}
        event = labels.record(scene, "x.png")["curves"][0]["events"][0]
        assert row["peak_C"] == event["truth"]["peak_C"] is not None
        assert row["dH"] == event["truth"]["dH"] is not None


def test_axis_label_anchors_on_each_panel(monkeypatch):
    def measure(scene, renderer):
        letter, = scene.texts.artists("other")
        return letter.get_window_extent(renderer).frozen()

    saved = observe_export(monkeypatch, measure)
    cfg = (load().only(["panels", "panel-letter"]).set("panels", rows=1, cols=2)
           .set("panel-letter", place="under the plot"))
    scene = make_plot(cfg, 3)
    for panel, box in zip(scene.panels, saved, strict=True):
        point = labels.final_points(panel)["cover_tl", 0]
        assert point[:2] == pytest.approx((box.x0, scene.image.size[1] - box.y1), abs=1e-9)


def test_failed_measurement_restores_layout_dpi(monkeypatch):
    seen = []

    def fail(scene, fig):
        seen.append(fig)
        assert fig.dpi == scene.spec.dpi
        raise RuntimeError("cover measurement")

    monkeypatch.setattr(draw, "cover_boxes", fail)
    with mpl.rc_context({"figure.dpi": 117}):
        with pytest.raises(RuntimeError, match="cover measurement"):
            make_plot(load().only(["event-word"]), 3)
    fig, = seen
    assert fig.dpi == 117
