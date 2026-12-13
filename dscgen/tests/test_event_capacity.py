"""Necessary vertical capacity at the x sections already measured by the event fitter."""
from itertools import product

import numpy as np
import pytest

from dscgen import event_layout


def overflow(boxes, up, frame, blocked):
    left, low, right, high = np.asarray(boxes, float).T
    sections = (left[:, None] <= left) & (right[:, None] > left)
    return event_layout._column_overflow(sections, low, high - low, np.asarray(up), frame, 1, blocked)


@pytest.mark.parametrize("up", [True, False])
def test_only_the_confined_part_of_a_column_overflows(monkeypatch, up):
    # All three fit in the frame and each fits alone. Two need 7 in the same 6-pixel band.
    low = [0, 6, 6] if up else [9, 3, 3]
    boxes = np.array([(0, b, 2, b + 3) for b in low], float)
    frame = (0, 0, 2, 12)
    rises = np.full(3, up)
    monkeypatch.setattr(event_layout, "_vertical_order", lambda *args: pytest.fail("unnecessary search"))
    assert event_layout._place(boxes, [0, 1, 2], boxes[:, :2], rises, frame, 1, [[], [], []]) is None
    assert overflow(boxes, rises, frame, [[], [], []])


@pytest.mark.parametrize("up", [True, False])
def test_exact_fit_roundoff_and_horizontal_touch(up):
    for shortage, reject in [(0, False), (1e-8, False), (1e-4, True)]:
        low = 2 + shortage if up else 4 - shortage
        boxes = [(0, low, 1, low + 3)] * 2
        assert overflow(boxes, [up, up], (0, 0, 2, 9), [[], []]) == reject
        boxes[1] = (1, low, 2, low + 3)
        assert not overflow(boxes, [up, up], (0, 0, 2, 9), [[], []])


@pytest.mark.parametrize("up", [True, False])
@pytest.mark.parametrize("reverse", [True, False])
def test_wall_clearance_is_a_relaxation_in_both_directions(up, reverse):
    # The search reserves a gap to each wall. The bound even permits a box to touch it.
    frame = (0, 0, 1, 12)
    low = 4 if up else 5
    boxes = [(0, low, 1, low + 3)] * 2
    for end, reject in [(5, False), (6, True)]:
        walls = [(-5, -1), (2, 4), (3, end), (3, end), (13, 16)]
        if not up:
            walls = [(12 - t, 12 - b) for b, t in walls]
        if reverse:
            walls.reverse()
        assert overflow(boxes, [up, up], frame, [walls, walls]) == reject


def test_feasible_search_keeps_offsets_and_budget(monkeypatch):
    # No fast owner order works. The original search places labels 2, 0, 1 at 0, 4, 6.
    boxes = np.array([(2, 2, 5, 3), (2, 2, 3, 4), (2, 6, 5, 9)], float)
    original, budgets = event_layout._vertical_order, []

    def search(*args):
        budgets.append(args[-1])
        return original(*args)

    monkeypatch.setattr(event_layout, "_vertical_order", search)
    shift = event_layout._place(boxes, [0, 1, 2], boxes[:, :2], np.array([True, True, False]),
                                (0, 0, 10, 10), 1, [[], [], []], budget=30)
    assert budgets == [30]
    np.testing.assert_array_equal(shift, [2, 4, -6])


def test_fast_placement_does_not_run_the_bound(monkeypatch):
    monkeypatch.setattr(event_layout, "_column_overflow", lambda *args: pytest.fail("unnecessary check"))
    boxes = np.array([(0, 0, 1, 2), (0, 1, 1, 3)], float)
    shift = event_layout._place(boxes, [0, 1], boxes[:, :2], np.ones(2, bool), (0, 0, 1, 5), 1, [[], []])
    np.testing.assert_array_equal(shift, [0, 2])


def test_no_false_rejection_on_exhaustive_integer_placements():
    # The middle label shares x with both neighbours. The other two may use the same height.
    walls = [[(4, 5), (3, 4)], [], [(1, 2)]]
    valid = [(a, b, c) for a, b, c in product(range(7), range(6), range(7))
             if a not in (3, 4) and c != 1
             and (a + 2 <= b or b + 3 <= a) and (c + 2 <= b or b + 3 <= c)]
    checked = 0
    for up in product((False, True), repeat=3):
        for low in product((0, 2, 4, 5), repeat=3):
            if not any(all((y >= start if rises else y <= start) for y, start, rises in zip(ys, low, up))
                       for ys in valid):
                continue
            a, b, c = low
            boxes = [(0, a, 3, a + 1), (1, b, 4, b + 2), (3, c, 5, c + 1)]
            assert not overflow(boxes, up, (0, 0, 5, 7), walls)
            checked += 1
    assert checked > 0
