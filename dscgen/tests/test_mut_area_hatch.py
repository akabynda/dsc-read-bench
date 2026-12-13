"""Item 97, area-hatch."""
import io

import numpy as np
import pytest
from matplotlib.colors import to_rgb
from PIL import Image, ImageDraw
from scipy import ndimage

from dscgen import MUTATORS, ConfigError, PlotFailed, load, make_plot
from dscgen.labels import columns, rows
from dscgen.mutators.area_hatch import FILL_ALPHA

from .helpers import with_test_mutators
from .test_points import check_scene

PEAKS = ["melting", "crystallization"]


def cfg_with(more=(), **values):
    cfg = load().only(["area-hatch", *more])
    return cfg.set("area-hatch", **values) if values else cfg


def several(**values):
    return (cfg_with(("event-number", "curve-count"), **values).set("event-number", count=[1, 3])
            .set("curve-count", count=[1, 2]))


_MADE = {}


def made():
    """Plots with one to three events on one or two curves, every peak marked, offsets from [1, 3]; made once."""
    if not _MADE:
        cfg = several(offset=[1, 3], events=["all"])
        _MADE["several"] = []
        for seed in range(10):
            try:
                _MADE["several"].append(make_plot(cfg, seed))
            except PlotFailed:
                continue
    return _MADE["several"]


def center(ev):
    return ev.truth["peak_C"] if ev.truth["peak_C"] is not None else ev.truth["tg_C"]


def bounds(c, ev):
    """The ends of the recording and half the way to each neighbouring event, °C."""
    here = center(ev)
    others = [center(e) for e in c.drawn_events if e is not ev]
    return (max([c.T[0]] + [(here + t) / 2 for t in others if t < here]),
            min([c.T[-1]] + [(here + t) / 2 for t in others if t > here]))


def to_pixels(s, xy):
    """Plot units of the main axes -> pixels of the saved image, from the recorded limits and box."""
    pts = dict(zip(s.points["names"], s.image.xy))
    (left, top), (right, _), (_, bottom) = pts[("box_tl",)], pts[("box_tr",)], pts[("box_bl",)]
    (x0, x1), (y0, y1) = s.geometry["xlim"], s.geometry["ylim"]
    x, y = np.asarray(xy, float).reshape(-1, 2).T
    return np.column_stack([left + (x - x0) / (x1 - x0) * (right - left),
                            bottom - (y - y0) / (y1 - y0) * (bottom - top)])


def difference(s, b):
    a1 = np.asarray(Image.open(io.BytesIO(s.output)).convert("RGB"), float)
    a0 = np.asarray(Image.open(io.BytesIO(b.output)).convert("RGB"), float)
    return np.abs(a1 - a0).max(axis=2), a1


def area_mask(s):
    """The marked areas, as the record gives their ends: between the drawn curve from T1 to T2 and the straight line
    joining its points there, as a pixel mask of the image."""
    canvas = Image.new("1", s.image.size, 0)
    draw = ImageDraw.Draw(canvas)
    for c in s.curves:
        for ev in c.drawn_events:
            if "area-hatch" in ev.info:
                (T1, T2), = ev.info["area-hatch"]["ends_C"]
                x1, x2 = s.units.x(T1), s.units.x(T2)
                inside = (c.x > x1) & (c.x < x2)
                x = np.concatenate([[x1], c.x[inside], [x2]])
                y = np.interp(x, c.x, c.y)
                draw.polygon([tuple(p) for p in to_pixels(s, np.column_stack([x, y]))], fill=1)
    return np.asarray(canvas, bool)


def test_ends_are_t_widths_from_the_top_within_the_bounds():
    """T1 = top - t1·w and T2 = top + t2·w, w the peak's FWHM, cut at the ends of the recording and half the way to a
    neighbouring event; steps get nothing."""
    n = cut = 0
    for s in made():
        t1, t2 = s.runs["area-hatch"].values["offset"]
        for c in s.curves:
            for ev in c.drawn_events:
                if ev.is_step:
                    assert "area-hatch" not in ev.info
                    continue
                (T1, T2), = ev.info["area-hatch"]["ends_C"]
                low, high = bounds(c, ev)
                w, top = ev.p["width_K"], ev.truth["peak_C"]
                assert T1 == pytest.approx(max(top - t1 * w, low), abs=0.01 * t1)
                assert T2 == pytest.approx(min(top + t2 * w, high), abs=0.01 * t2)
                assert low <= T1 < top < T2 <= high
                cut += (T1 == low) + (T2 == high)
                n += 1
    assert n >= 15 and cut >= 3


def test_only_the_area_between_the_curve_and_the_line_changes():
    """The label rows are those of the plot without the mutator; the image changes only on the areas (and their
    edges); a fill covers them in the curve's colour, a fraction FILL_ALPHA over the white, a hatch partly."""
    cols = columns(MUTATORS)
    looks = set()
    for s in made()[:6]:
        look = s.runs["area-hatch"].values["look"][0]
        b = make_plot(several(offset=[1, 3]).set("area-hatch", on=False), s.seed)
        assert rows(s, "x.png", cols) == rows(b, "x.png", cols)
        d, image = difference(s, b)
        mask = area_mask(s)
        assert not (d > 30)[~ndimage.binary_dilation(mask, iterations=3)].any(), s.seed
        lines = Image.new("1", s.image.size, 0)
        for c in s.curves:
            ImageDraw.Draw(lines).line([tuple(p) for p in to_pixels(s, np.column_stack([c.x, c.y]))], fill=1)
        core = ndimage.binary_erosion(mask, iterations=4) & ~ndimage.binary_dilation(np.asarray(lines, bool),
                                                                                       iterations=4)  # off the lines
        share = (d[core] > 30).mean()
        if look == "fill":
            assert share > 0.98
            background = s.spec.facecolor or "white"
            color = s.curves[0].color if len(s.curves) == 1 else None
            if color is not None:
                want = 255 * ((1 - FILL_ALPHA) * np.array(to_rgb(background)) + FILL_ALPHA * np.array(to_rgb(color)))
                assert np.abs(np.median(image[core], axis=0) - want).max() < 3
        else:
            assert 0.1 < share < 0.7
        looks.add(look)
    assert looks == {"hatch", "fill"}


@pytest.mark.parametrize("look", ["hatch", "fill"])
def test_coincident_chord_keeps_dashes_and_area(look):
    cfg = (cfg_with(["peak-line"], offset=[1.5, 1.5], look=[look]).set("base", event=["melting"])
           .set("peak-line", offset=[1.5, 1.5], line=["dashed"]))
    both = make_plot(cfg, 2)
    area = make_plot(cfg.set("peak-line", on=False), 2)
    dashed = make_plot(cfg.set("area-hatch", on=False), 2)
    solid = make_plot(cfg.set("peak-line", line=["solid"]), 2)
    assert solid.output == area.output  # no second stroke even for the solid style
    c = both.curves[0]
    ev, = c.drawn_events
    assert ev.info["peak-line"] == ev.info["area-hatch"] == area.curves[0].drawn_events[0].info["area-hatch"]
    assert [l.get_linestyle() for l in c.handle.axes.lines if l is not c.handle] == ["--"]
    assert rows(both, "x.png", columns(MUTATORS)) == rows(area, "x.png", columns(MUTATORS))

    # Away from the outline the same area remains. At the chord, dark pixels of the solid
    # stroke must give way to light gaps where standalone dashes leave the background clear.
    core = ndimage.binary_erosion(area_mask(both), iterations=4)
    a, d, b = [np.asarray(s.image.img.convert("L")) for s in (area, dashed, both)]
    assert np.array_equal(a[core], b[core]) and (a[core] != d[core]).any()
    gaps = (a < 64) & (d > 240)
    assert (b[gaps] > 128).any()


def test_only_exact_coincidences_on_the_same_branch_share_a_chord():
    with with_test_mutators() as base:
        cfg = (base.only(["peak-line", "area-hatch", "test-branch"]).set("base", event=["melting"])
               .set("peak-line", offset=[1.5, 1.5], line=["dashed"], events=["one per curve"])
               .set("area-hatch", offset=[1.5, 1.5], events=["one per curve"]))
        c = make_plot(cfg, 5).curves[0]
        assert c.info["peak-line"]["peak"] == [[1, 0]] and c.info["area-hatch"]["peak"] == [[0, 0]]
        assert c.events[0].info["area-hatch"] == c.branches[0].events[0].info["peak-line"]
        assert len(c.handle.axes.lines) == 4  # two curves, two chords

    cfg = (cfg_with(["peak-line"], offset=[1.5, 1.5]).set("base", event=["melting"])
           .set("peak-line", offset=[1.50000001, 1.50000001], line=["dashed"]))
    c = make_plot(cfg, 2).curves[0]
    ev, = c.drawn_events
    assert ev.info["peak-line"] != ev.info["area-hatch"]
    assert [l.get_linestyle() for l in c.handle.axes.lines if l is not c.handle] == ["--", "-"]


def test_one_per_curve():
    cfg = (load().only(["area-hatch", "event-number", "curve-count"]).set("event-number", count=[3, 3])
           .set("curve-count", count=[2, 3]).set("area-hatch", events=["one per curve"]))
    for seed in range(5):
        try:
            s = make_plot(cfg, seed)
        except PlotFailed:
            continue
        for c in s.curves:
            marked = [ev for ev in c.drawn_events if "area-hatch" in ev.info]
            assert len(marked) == min(1, sum(not ev.is_step for ev in c.drawn_events))
            assert all(not ev.is_step for ev in marked)


def test_points_stay_on_the_curves():
    cfg = several().set("base", noise="low")
    n = 0
    for seed in range(6):
        try:
            n += check_scene(make_plot(cfg, seed))
        except PlotFailed:
            continue
    assert n >= 6


def test_one_per_curve_counts_its_branches():
    """One random peak of each curve among the curve and its branches (test-branch: a copy of each curve's drawn
    events on a branch), recorded in the curve's info as [branch, event]."""
    seen = set()
    with with_test_mutators() as base:
        cfg = (base.only(["area-hatch", "event-number", "test-branch"]).set("base", event=PEAKS)
               .set("event-number", count=[1, 2]).set("area-hatch", events=["one per curve"]))
        for seed in range(8):
            s = make_plot(cfg, seed)
            for c in s.curves:
                marked = [[line.branch, ev.index] for line in c.lines for ev in line.drawn_events
                          if "area-hatch" in ev.info]
                assert len(marked) == 1 and len(c.branches) == 1
                assert c.info["area-hatch"]["peak"] == marked
                seen.add(marked[0][0])
    assert seen == {0, 1}


def test_limits():
    for values in ({"offset": [0.5, 2]}, {"offset": [2, 1.5]}, {"look": ["dots"]}, {"events": ["some"]}):
        with pytest.raises(ConfigError):
            cfg_with(**values)
    cfg_with(offset=[1, 1], look=["fill"], events=["one per curve"])
