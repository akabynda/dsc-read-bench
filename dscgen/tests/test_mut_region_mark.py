"""Item 100, region-mark; and the constructions of items 91-97 and 100 together with event-number and curve-count."""
import io

import numpy as np
import pytest
from PIL import Image

from dscgen import MUTATORS, ConfigError, PlotFailed, load, make_plot
from dscgen.labels import AREA_FIELDS, CORNERS, FLAGS, POINTS, ROLES, SIDES, VISIBILITY, columns, rows

from .helpers import ink
from .test_points import check_scene, ink_near

CONSTRUCTIONS = ["tangent", "peak-line", "peak-limits", "top-mark", "vertical-line", "horizontal-line", "area-hatch",
                 "region-mark"]
# label columns that follow the axis limits, the box and the pixels
GEOMETRY = {"xlim0", "xlim1", "ylim0", "ylim1", "ax_left", "ax_bottom", "ax_w", "ax_h", "y_offset_text", "x_step",
            "y_step", *(f"{n}_{p}" for n in POINTS + ROLES + SIDES + CORNERS for p in ("x", "y") + FLAGS),
            *(f"{n}_{p}" for n in POINTS + ROLES + SIDES for p in ("covered", *VISIBILITY)), *AREA_FIELDS}


def cfg_with(more=(), **values):
    cfg = load().only(["region-mark", *more])
    return cfg.set("region-mark", **values) if values else cfg


def several(**values):
    return (cfg_with(("event-number", "curve-count"), **values).set("event-number", count=[1, 3])
            .set("curve-count", count=[1, 2]))


_MADE = {}


def made():
    """Plots with one to three events on one or two curves, widths from [1, 5] and heights from [1, 3], a solid line;
    made once for this file."""
    if not _MADE:
        _MADE["several"] = []
        for seed in range(10):
            try:
                _MADE["several"].append(make_plot(several(width=[1, 5], height=[1, 3], line=["solid"]), seed))
            except PlotFailed:
                continue
    return _MADE["several"]


def to_pixels(s, xy):
    """Plot units of the main axes -> pixels of the saved image, from the recorded limits and box."""
    pts = dict(zip(s.points["names"], s.image.xy))
    (left, top), (right, _), (_, bottom) = pts[("box_tl",)], pts[("box_tr",)], pts[("box_bl",)]
    (x0, x1), (y0, y1) = s.geometry["xlim"], s.geometry["ylim"]
    x, y = np.asarray(xy, float).reshape(-1, 2).T
    return np.column_stack([left + (x - x0) / (x1 - x0) * (right - left),
                            bottom - (y - y0) / (y1 - y0) * (bottom - top)])


def others(rows_):
    """Compare truth independently of the axis limits, point coordinates and covers."""
    return [{k: v for k, v in r.items() if k not in GEOMETRY} for r in rows_]


def check_pixels(rows_):
    """Each row's peak or Tg pixel is where its limit and box columns put the right answer and event_y."""
    for r in rows_:
        kind = "tg" if r["tg_C"] is not None else "peak"
        left, right, top, bottom = r["box_tl_x"], r["box_tr_x"], r["box_tl_y"], r["box_bl_y"]
        x = r[f"{kind}_C"] + (273.15 if r["x_unit"] == "K" else 0)
        assert abs(r[f"{kind}_x"] - (left + (x - r["xlim0"]) / (r["xlim1"] - r["xlim0"]) * (right - left))) < 1e-6
        y = bottom - (r["event_y"] - r["ylim0"]) / (r["ylim1"] - r["ylim0"]) * (bottom - top)
        assert abs(r[f"{kind}_y"] - y) < 1e-6
        for side in SIDES:
            x = r[side + "_C"] + (273.15 if r["x_unit"] == "K" else 0)
            assert abs(r[side + "_x"] - (left + (x - r["xlim0"]) / (r["xlim1"] - r["xlim0"]) * (right - left))) < 1e-6


def outline(s):
    """Points along the outline, pixels, 400 of them."""
    (x, y, w, h), = s.runs["region-mark"].values["region"]
    t = np.linspace(0, 1, 400, endpoint=False)
    if s.runs["region-mark"].values["shape"][0] == "oval":
        xy = np.column_stack([x + w / 2 * np.cos(2 * np.pi * t), y + h / 2 * np.sin(2 * np.pi * t)])
    else:
        corners = np.array([(x - w / 2, y - h / 2), (x + w / 2, y - h / 2), (x + w / 2, y + h / 2),
                            (x - w / 2, y + h / 2), (x - w / 2, y - h / 2)])
        u = t * 4
        k = u.astype(int)
        xy = corners[k] + (u - k)[:, None] * (corners[k + 1] - corners[k])
    return to_pixels(s, xy)


def marked(s):
    """(curve, event) of the event the figure is drawn round."""
    (i, branch, j), = s.runs["region-mark"].values["event"]
    c = s.curves[i] if not branch else s.curves[i].branches[branch - 1]
    return c, next(ev for ev in c.drawn_events if ev.index == j)


def test_the_figure_round_one_event():
    """Centred on the event's top or Tg and on the middle of the drawn curve's span over the figure's width; p1 event
    widths wide (the FWHM of a peak, the generator's width of a step) and p2 times that span high; drawn whole, inside
    the axes, its line inked along its whole length."""
    kinds, shapes = set(), set()
    for s in made():
        c, ev = marked(s)
        p1, p2 = s.runs["region-mark"].values["width"][0], s.runs["region-mark"].values["height"][0]
        (x, y, w, h), = s.runs["region-mark"].values["region"]
        top = ev.truth["tg_C"] if ev.is_step else ev.truth["peak_C"]
        assert x == s.units.x(top)
        assert w == pytest.approx(p1 * ev.p["width_K"], abs=0.01 * p1)
        a, b = x - w / 2, x + w / 2
        xs = np.concatenate([[a, b], c.x[(c.x > a) & (c.x < b)]])
        ys = np.interp(xs, c.x, c.y)
        assert y == pytest.approx((ys.min() + ys.max()) / 2, rel=1e-12, abs=1e-12)
        assert h == pytest.approx(p2 * np.ptp(ys), rel=1e-12)
        (x0, x1), (y0, y1) = sorted(s.geometry["xlim"]), sorted(s.geometry["ylim"])
        assert x0 <= a and b <= x1 and y0 <= y - h / 2 and y + h / 2 <= y1
        image = ink(Image.open(io.BytesIO(s.output)))
        on = [ink_near(image, px, py, r=1) > 0.5 for px, py in outline(s)]
        assert np.mean(on) > 0.97, s.seed
        kinds.add(ev.is_step)
        shapes.add(s.runs["region-mark"].values["shape"][0])
    assert kinds == {True, False} and shapes == {"rectangle", "oval"}


def test_the_limits_take_the_outline_in_and_the_rows_follow():
    """With the protocol's sizes no outline is cut by the frame. The limits only grow, by the outline; the rows keep
    every other column of the plot without the mutator, and their pixels follow the limits drawn."""
    cols = columns(MUTATORS)
    grown = 0
    for k, s in enumerate([make_plot(cfg_with(), seed) for seed in range(6)] + made()[:4]):
        (x, y, w, h), = s.runs["region-mark"].values["region"]
        (x0, x1), (y0, y1) = sorted(s.geometry["xlim"]), sorted(s.geometry["ylim"])
        assert x0 <= x - w / 2 and x + w / 2 <= x1 and y0 <= y - h / 2 and y + h / 2 <= y1, s.seed
        b = make_plot((cfg_with() if k < 6 else several()).set("region-mark", on=False), s.seed)
        (bx0, bx1), (by0, by1) = sorted(b.geometry["xlim"]), sorted(b.geometry["ylim"])
        assert x0 <= bx0 and bx1 <= x1 and y0 <= by0 and by1 <= y1
        grown += (y0, y1) != (by0, by1)
        r, r0 = rows(s, "x.png", cols), rows(b, "x.png", cols)
        assert others(r) == others(r0)
        check_pixels(r)
    assert grown >= 6


def test_one_event_of_the_plot():
    events = set()
    for s in made():
        (i, branch, j), = s.runs["region-mark"].values["event"]
        assert branch == 0 and 0 <= j < len(s.curves[i].drawn_events)
        assert len(s.runs["region-mark"].values["region"]) == 1
        events.add((i, j))
    assert len(events) >= 2


def test_points_stay_on_the_curves():
    cfg = several().set("base", noise="low")
    n = 0
    for seed in range(6):
        try:
            n += check_scene(make_plot(cfg, seed))
        except PlotFailed:
            continue
    assert n >= 6


def test_limits():
    for values in ({"width": [0.5, 2]}, {"height": [2, 1.5]}, {"shape": ["circle"]}, {"line": ["dotted"]}):
        with pytest.raises(ConfigError):
            cfg_with(**values)
    cfg_with(width=[1, 1], height=[1, 1], shape=["oval"], line=["dashed"])


def test_every_construction_with_several_events_and_curves():
    """Items 91-97 and 100 all on, with event-number and curve-count: plots are made (or skipped by PlotFailed);
    physical truth stays the same and pixels follow the limits drawn. The points stay on the curves."""
    cfg = (load().only([*CONSTRUCTIONS, "event-number", "curve-count"]).set("base", noise="low")
           .set("event-number", count=[1, 4]).set("curve-count", count=[1, 3]))
    plain = cfg.update({"mutators": {key: {"on": False} for key in CONSTRUCTIONS}})
    cols = columns(MUTATORS)
    made_ = points = 0
    for seed in range(12):
        try:
            s = make_plot(cfg, seed)
        except PlotFailed:
            continue
        made_ += 1
        assert all(s.runs[key].applied for key in CONSTRUCTIONS)
        r = rows(s, "x.png", cols)
        reference = rows(make_plot(plain, seed), "x.png", cols)
        assert others(r) == others(reference)
        if seed == 6:
            # A construction crossing this endpoint leaves it visible under either name.
            for name in ("end", "right"):
                for flag in VISIBILITY:
                    assert reference[1][f"{name}_{flag}"] is False
                    assert r[1][f"{name}_{flag}"] is False
        check_pixels(r)
        points += check_scene(s)
    assert made_ >= 10 and points >= 15
