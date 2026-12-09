"""Item 79, cut-tip."""
import csv
import io

import numpy as np
import pytest
from PIL import Image

from dscgen import ConfigError, PlotFailed, generate, load, make_plot
from dscgen.draw import AxisLimits
from dscgen.labels import final_points

from .helpers import ink
from .test_mut_x_margin import blue, box
from .test_points import ink_near

KEY = "cut-tip"


def cfg_with(share, side, *more):
    return load().only([KEY, *more]).set(KEY, share=share, side=side).set("base", style="plain", noise="low")


def expected_edge(s, high):
    """From the drawn lines: the median of the line holding the farthest point on that side, and that point."""
    lines = [c.y for c in s.curves]
    far = max(lines, key=np.nanmax) if high else min(lines, key=np.nanmin)
    return float(np.nanmedian(far)), float(np.nanmax(far) if high else np.nanmin(far))


def test_the_edge_is_the_drawn_share_of_the_way_from_the_median_to_the_farthest_point():
    for side in ("top", "bottom"):
        for seed in range(8):
            s = make_plot(cfg_with([0.55, 0.95], side), seed)
            (share,) = s.runs[KEY].values["share"]
            high = side == "top"
            y0, y1 = expected_edge(s, high)
            lo, hi = s.geometry["ylim"]
            ys = np.concatenate([c.y for c in s.curves])
            default = AxisLimits().resolve(np.nanmin(ys), np.nanmax(ys))  # the other side keeps its margin
            if high:
                assert hi == pytest.approx(y0 + share * (y1 - y0)) and lo == pytest.approx(default[0])
            else:
                assert lo == pytest.approx(y0 + share * (y1 - y0)) and hi == pytest.approx(default[1])
            assert s.spec.limits["y"].cut == (("high",) if high else ("low",))


def test_the_line_is_cut_at_the_frame():
    """On the picture the line runs into the cutting edge of the frame and nothing of it is drawn beyond the frame."""
    for side in ("top", "bottom"):
        for seed in range(6):
            s = make_plot(cfg_with([0.55, 0.9], side), seed)
            x0, x1, top, bottom = box(s)
            b = blue(s)
            rows = np.flatnonzero(b[:, int(x0) + 2:int(x1) - 1].any(axis=1))
            if side == "top":
                assert rows[0] >= top - 1 and rows[0] <= top + 2  # the line runs into the top edge
            else:
                assert rows[-1] <= bottom + 1 and rows[-1] >= bottom - 3
            assert not b[:int(top) - 2].any() and not b[int(bottom) + 3:].any()  # no line beyond the frame


def test_points_beyond_the_frame_keep_their_rows(tmp_path):
    """A peak pointing to the cut side has its top beyond the edge: its row stays, its point is outside the box and
    beyond that edge on the picture; the onset, on the baseline, stays inside."""
    for event, side in (("melting", "bottom"), ("crystallization", "top")):  # exo up: melting points down
        cfg = cfg_with([0.55, 0.7], side).set("base", event=event, convention="exo_up")
        out = generate(cfg, 6, 300, tmp_path / event)
        rows = list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))
        assert len(rows) == 6
        for r in rows:
            assert r["peak_C"] and r["dH"] and r["peak_inside_box"] == "False" and r["onset_inside_box"] == "True"
            top, bottom, y = float(r["box_tl_y"]), float(r["box_bl_y"]), float(r["peak_y"])
            assert y < top if side == "top" else y > bottom
            lo, hi = float(r["ylim0"]), float(r["ylim1"])
            assert not lo <= float(r["event_y"]) <= hi


def test_numbers_growing_down_cut_the_top_of_the_picture():
    cfg = cfg_with([0.6, 0.8], "top", "y-sign")
    for seed in range(4):
        s = make_plot(cfg, seed)
        assert s.spec.limits["y"].cut == ("low",)  # the top of the picture is the numbers' low end
        _, _, top, _ = box(s)
        rows = np.flatnonzero(blue(s).any(axis=1))
        assert top - 1 <= rows[0] <= top + 2


def test_points_on_ink_where_inside():
    cfg = cfg_with([0.55, 0.95], ["top", "bottom"], "event-number").set("event-number", count=[1, 3])
    n = 0
    for seed in range(10):
        try:
            s = make_plot(cfg, seed)
        except PlotFailed:
            continue
        a = ink(Image.open(io.BytesIO(s.output)))
        for (kind, *_), (x, y, inside, _) in final_points(s).items():
            if kind in ("peak", "tg") and inside:
                assert ink_near(a, x, y) > 0.5, (seed, kind)
                n += 1
    assert n >= 8


def test_limits():
    for share in ([0.5, 0.8], [0.6, 1], [0.4, 0.6], [0.9, 0.6]):
        with pytest.raises(ConfigError):
            cfg_with(share, "top")
    with pytest.raises(ConfigError):
        cfg_with([0.6, 0.8], "left")
