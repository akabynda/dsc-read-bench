"""The text registry: groups, styles, boxes; and the helpers that place texts in corners, beside events, at curves."""
import numpy as np
import pytest

from dscgen import make_plot
from dscgen.texts import CORNERS, free_corner

from .helpers import with_test_mutators


def test_helpers_place_and_stack_texts():
    with with_test_mutators() as cfg:
        cfg = cfg.only(["test-texts"]).set("base", noise="low")
        for seed in range(8):
            s = make_plot(cfg, seed)
            info = s.info
            first, second = info["corner_boxes"]["first"], info["corner_boxes"]["second"]
            if info["corner"].startswith("upper"):
                assert second[3] <= first[1] + 1e-6  # the second under the first
            else:
                assert second[1] >= first[3] - 1e-6
            assert info["corner"] in s.spec.corners_taken
            boxes = iter(info["event_boxes"])
            for (x, y), side, is_step in info["anchors"]:
                a, b = next(boxes), next(boxes)
                for box in (a, b):
                    assert (box[1] >= y - 1e-6) if side == "up" else (box[3] <= y + 1e-6), (seed, side)
                    if is_step:
                        assert box[0] >= x - 1e-6  # after the step
                    else:
                        assert box[0] < x < box[2]  # centered on the top
                assert (b[1] >= a[3] - 1e-6) if side == "up" else (b[3] <= a[1] + 1e-6)  # stacked outward
            name, (x0, y0) = info["name_box"], info["start"]
            assert abs(name[0] - x0) < 1e-3 and (name[1] >= y0 or name[3] <= y0)  # above or below the start, inward
            assert inside(name, info["axes_box"]), seed
            assert info["labels"] == [(13.0, "bold"), (13.0, "bold")] and info["ticks"] == [6.0]
            owners = info["owners"]
            assert owners["events"] == [(0, ev.index) for ev in s.curves[0].drawn_events for _ in "ab"]
            assert owners["per_event"] == [["a", "b"]] * len(s.curves[0].drawn_events)
            assert owners["name"] == [(0, None)] and owners["corner"] == [(None, None)] * 2


def inside(box, frame, tol=1e-6):
    return frame[0] - tol <= box[0] and box[2] <= frame[2] + tol and frame[1] - tol <= box[1] and box[3] <= frame[3] + tol


def test_vertical_texts_beside_an_event_stack_by_their_length():
    with with_test_mutators() as cfg:
        cfg = cfg.only(["test-texts"]).set("base", noise="low").set("test-texts", rotation=[90])
        cfg = cfg.set("base", event=["melting", "crystallization", "glass_transition"])
        for seed in range(6):
            s = make_plot(cfg, seed)
            boxes = iter(s.info["event_boxes"])
            for (x, y), side, is_step in s.info["anchors"]:
                a, b = next(boxes), next(boxes)
                assert a[3] - a[1] > 2 * (a[2] - a[0])  # vertical
                for box in (a, b):
                    assert (box[1] >= y - 1e-6) if side == "up" else (box[3] <= y + 1e-6), (seed, side)
                assert (b[1] >= a[3] - 1e-6) if side == "up" else (b[3] <= a[1] + 1e-6), seed  # no overlap


def test_texts_beside_an_event_go_beyond_its_tip_on_inverted_axes():
    """With the y axis inverted (a sign change of the printed numbers) a peak's tip points the other way on the screen,
    and the texts follow it; with the x axis inverted "after a step" is to the left."""
    with with_test_mutators() as cfg:
        base = cfg.only(["test-texts"]).set("base", noise="low", event=["melting", "crystallization", "glass_transition"])
        for on, flip_y, flip_x in ((["test-printed"], True, False), (["test-invert-x"], False, True)):
            c = base.only(["test-texts"] + on).set("test-printed", how=["sign"])
            for seed in range(4):
                s = make_plot(c, seed)
                boxes = iter(s.info["event_boxes"])
                for (x, y), side, is_step in s.info["anchors"]:
                    screen_up = (side == "up") != flip_y
                    for box in (next(boxes), next(boxes)):
                        assert (box[1] >= y - 1e-6) if screen_up else (box[3] <= y + 1e-6), (on, seed, side)
                        if is_step:
                            assert (box[2] <= x + 1e-6) if flip_x else (box[0] >= x - 1e-6), (on, seed)


def test_texts_in_the_legends_corner_start_beyond_the_legend():
    def overlap(a, b):
        return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
    with with_test_mutators() as cfg:
        cfg = cfg.only(["test-curves", "test-corner-legend"]).set("test-curves", k=[3, 3])
        found = 0
        for when in ("draw_axes", "draw_curves"):  # placed before the legend, or after it
            for seed in range(10):
                s = make_plot(cfg.set("test-corner-legend", when=when), seed)
                if not s.layout["legend"]:
                    continue
                found += 1
                first, second = s.info["corner_boxes"]
                legend = s.info["legend_box"]
                assert not overlap(first, legend) and not overlap(second, legend), (when, seed)
                if s.info["corner"].startswith("upper"):
                    assert first[3] <= legend[1] and second[3] <= first[1] + 1e-6  # under the legend, in order
                else:
                    assert first[1] >= legend[3] and second[1] >= first[3] - 1e-6
                assert all(inside(b, s.info["axes_box"]) for b in (first, second))
        assert found >= 4


def test_free_corner_avoids_the_legend():
    with with_test_mutators() as cfg:
        cfg = cfg.only(["test-curves"]).set("test-curves", k=[3, 3])
        legends = [s for s in (make_plot(cfg, seed) for seed in range(12)) if s.layout["legend"]]
        assert legends
        rng = np.random.default_rng(0)
        for s in legends:
            assert all(free_corner(s, rng) != s.layout["corner"] for _ in range(20))
        s = legends[0]
        s.spec.corners_taken.update(CORNERS)
        assert free_corner(s, rng) in CORNERS  # every corner taken: any of them


def test_unknown_groups_and_corners():
    with with_test_mutators() as cfg:
        s = make_plot(cfg, 1)
    with pytest.raises(KeyError, match="unknown text group"):
        s.texts.style("subtitles", fontsize=8)
    from dscgen.texts import text_in_corner
    with pytest.raises(ValueError, match="unknown corner"):
        text_in_corner(s, "x", "middle")
