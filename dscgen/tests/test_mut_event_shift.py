"""Item 6, event-shift."""
import io

import numpy as np
import pytest
from PIL import Image

from dscgen import ConfigError, load, make_plot

from .helpers import ink, with_test_mutators


def edge_distances(s, c):
    """How far each event of the curve ends from the nearer window edge, K (negative: past the edge)."""
    w, r = s.window, s.rules
    lo, hi = w.mid - w.width / 2, w.mid + w.width / 2
    out = []
    for ev in c.events:
        left, right = ev.reach(w.width, r.reach_level)
        out.append(min(ev.center - left - lo, hi - ev.center - right))
    return out


def tops_on_ink(s):
    a = ink(Image.open(io.BytesIO(s.output)))
    for (kind, *_), (x, y) in zip(s.points["names"], s.image.xy):
        if kind in ("peak", "tg"):
            col, row = int(np.floor(x)), int(np.floor(y))
            assert a[max(row - 2, 0):row + 3, max(col - 2, 0):col + 3].max() > 0.5, (s.seed, kind, x, y)


@pytest.mark.parametrize("keys", [["event-number", "event-shift"], ["event-number", "event-shift", "event-gap"]])
def test_events_reach_the_window_edge_and_stay_whole(keys):
    cfg = load().only(keys).set("event-number", count=[2, 6]).set("base", noise="low")
    nearest = []
    for seed in range(20):
        s = make_plot(cfg, seed)
        assert s.rules.margin_K == 0
        for c in s.curves:
            d = edge_distances(s, c)
            assert min(d) >= -1e-9  # whole inside the window
            nearest.append(min(d))
            for ev in c.drawn_events:  # right answers inside the window, points on the line
                top = ev.truth["tg_C"] if ev.is_step else ev.truth["peak_C"]
                assert c.T[0] < top < c.T[-1]
        if min(nearest[-len(s.curves):]) < 1:
            tops_on_ink(s)
    assert sum(d < 1 for d in nearest) >= 3  # closer than the core's 5 K margin allows
    assert sum(d < 5 for d in nearest) >= 10


def test_a_lone_event_placed_by_the_core_reaches_the_edge():
    with with_test_mutators() as cfg:  # test-wide-alone: triple widths, a lone event placed as several are
        nearest = []
        for seed in range(20):
            s = make_plot(cfg.only(["test-wide-alone", "event-shift"]), seed)
            (d,) = edge_distances(s, s.curves[0])
            assert d >= -1e-9
            nearest.append(d)
        assert sum(d < 5 for d in nearest) >= 3


def test_a_lone_event_is_the_base_plot():
    for seed in range(4):
        assert make_plot(load().only(["event-shift"]), seed).output == make_plot(load(), seed).output


def test_limits():
    with pytest.raises(ConfigError, match="unknown settings"):
        load().set("event-shift", margin=2)
