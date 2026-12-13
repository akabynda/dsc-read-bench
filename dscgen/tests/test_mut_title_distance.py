"""Item 43, title-distance."""
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from dscgen import ConfigError, PlotFailed, load, make_plot

from .helpers_labels import probe, probing
from .helpers_pixels import check_on_ink


def cfg63(distance, keys=("title-distance",)):
    return {"title-distance": {"distance": distance}}


def gaps_pt(s):
    """Distance in points from the numbers to the label on each axis: the label's edge facing the numbers."""
    p = probe(s)
    width, height = (v * p["dpi"] for v in p["size"])
    to_pt = 72 / p["dpi"]
    x_gap = (p["xticks"][1] - p["xbox"][3]) * height * to_pt  # numbers' bottom edge above the label's top edge
    y_gap = (p["yticks"][0] - p["ybox"][2]) * width * to_pt   # numbers' left edge right of the label's right edge
    return x_gap, y_gap


def test_the_measured_distance_is_the_drawn_one_on_each_axis():
    with probing() as cfg:
        for d in (-0.1, 0.0, 4.0, 11.5, 30.0):
            for seed in range(5):
                s = make_plot(cfg(["title-distance"], **cfg63([d, d])), seed)
                x_gap, y_gap = gaps_pt(s)
                assert x_gap == pytest.approx(d, abs=1.0) and y_gap == pytest.approx(d, abs=1.0), (d, x_gap, y_gap)
        s = make_plot(cfg(["title-distance"], **cfg63([-8, 30])), 2)
        x, y = s.runs["title-distance"].values["distance"]  # the axes draw independently
        x_change, y_change = s.runs["title-distance"].values["layout_changes"]
        assert x_change["axis"] == ["main", "x"] and -8 <= x_change["drawn"] < x_change["effective"] == x
        assert y_change["axis"] == ["main", "y"] and -8 <= y_change["drawn"] < y_change["effective"] == y
        assert s.spec.labelpad == (x, y)
        assert x != y and -8 <= min(x, y) and max(x, y) <= 30
        x_gap, y_gap = gaps_pt(s)
        assert x_gap == pytest.approx(x, abs=1.0) and y_gap == pytest.approx(y, abs=1.0)


def test_a_negative_distance_can_overlap_the_number_boxes_without_touching_ink():
    with probing() as cfg:
        s = make_plot(cfg(["title-distance"], **cfg63([-1, -1])), 3)
        p = probe(s)
        assert p["xbox"][3] > p["xticks"][1] and p["ybox"][2] > p["yticks"][0]  # label edge past the numbers' edge
        s = make_plot(cfg(["title-distance"], **cfg63([-8, 30])), 0)
        values = s.runs["title-distance"].values
        assert max(values["distance"]) < 0 and "layout_changes" not in values
        assert gaps_pt(s) == pytest.approx(values["distance"], abs=1.0)


def test_fixed_negative_distance_cannot_merge_the_letters():
    cfg = load().only(["title-distance"]).set("title-distance", distance=-8)
    for seed in range(6):
        with pytest.raises(PlotFailed, match=r"text collision at 100 dpi .* panel 0 main"):
            make_plot(cfg, seed)
    for seed in range(4):
        with pytest.raises(PlotFailed, match="text collision"):
            make_plot(cfg.set("base", noise="low"), seed)
    extra = load().only(["curve-count", "title-distance", "right-scale", "second-quantity", "y-title-turn"])
    extra = extra.set("curve-count", count=2)
    for seed, turn in ((5, "top to bottom"), (15, "bottom to top"), (5, "horizontal")):
        with pytest.raises(PlotFailed, match="text collision"):
            make_plot(extra.set("title-distance", distance=-8).set("y-title-turn", turn=turn), seed)
    with pytest.raises(PlotFailed, match=r"text collision at 150 dpi .* panel 0 right"):
        make_plot(extra.set("title-distance", distance=-0.5).set("y-title-turn", turn="bottom to top"), 15)


@pytest.mark.parametrize("distance", [-0.1, 11, 30, [-8, 30]])
def test_extra_scales_get_independent_distances_and_stay_apart(distance):
    keys = ["curve-count", "title-distance", "right-scale", "second-quantity", "y-title-turn"]
    cfg = load().only(keys).set("curve-count", count=2).set("title-distance", distance=distance)
    for seed, turn in ((5, "top to bottom"), (15, "bottom to top"), (5, "horizontal")):
        s = make_plot(cfg.set("y-title-turn", turn=turn), seed)
        main, right, mass = s.curves[0].handle.figure.axes
        fig = main.figure
        fig.set_dpi(s.spec.dpi)
        FigureCanvasAgg(fig).draw()
        r = fig.canvas.get_renderer()
        distances = s.runs["title-distance"].values["distance"]
        assert distances == [axis.labelpad for axis in (main.xaxis, main.yaxis, right.yaxis, mass.yaxis)]
        if isinstance(distance, list):
            assert len(set(distances)) == 4 and all(-8 <= d <= 30 for d in distances)
        else:
            assert distances == [distance] * 4
        for ax, pad in zip((right, mass), distances[2:]):
            axis = ax.yaxis
            ticks = [t.label2.get_window_extent(r) for t in axis._update_ticks()
                     if t.label2.get_visible() and t.label2.get_text()]
            label = axis.label.get_window_extent(r)
            assert (label.x0 - max(b.x1 for b in ticks)) * 72 / fig.dpi == pytest.approx(pad, abs=1)
            if pad > 0:
                assert not any(label.overlaps(box) for box in ticks)
            assert fig.bbox.contains(*label.p0) and fig.bbox.contains(*label.p1)
        assert mass.yaxis.get_tightbbox(r).x1 < right.yaxis.get_tightbbox(r).x0


def test_shared_y_label_must_clear_the_numbers_on_every_strip():
    cfg = load().only(["curve-count", "strips", "title-distance"]).set("curve-count", count=4)
    cfg = cfg.set("strips", scales="own scales").set("title-distance", distance=[-8, 8])
    scene = make_plot(cfg, 1)
    fig = scene.curves[0].handle.figure
    main = fig.axes[0]
    values = scene.runs["title-distance"].values
    change, = values["layout_changes"]
    x, y = values["distance"]
    assert change["axis"] == ["main", "y"] and -8 <= change["drawn"] < change["effective"] == y <= 8
    assert (main.xaxis.labelpad, main.yaxis.labelpad) == (x, y) == scene.spec.labelpad
    assert not main.get_yticklabels()
    FigureCanvasAgg(fig)
    for dpi in (100, scene.spec.dpi):
        fig.set_dpi(dpi)
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        ticks = [t.label1 for c in scene.curves for t in c.handle.axes.yaxis._update_ticks()
                 if t.label1.get_visible() and t.label1.get_text()]
        assert "−30" in {t.get_text() for t in ticks}
        label = main.yaxis.label.get_window_extent(r)
        numbers = min(t.get_window_extent(r).x0 for t in ticks)
        assert (numbers - label.x1) * 72 / dpi == pytest.approx(y, abs=1.0)


def test_axes_make_room_for_labels_on_the_original_canvas():
    with probing() as cfg:
        for seed in range(6):
            base = make_plot(cfg([]), seed)
            for d in (-0.1, 4.0, 30.0, 60.0):
                s = make_plot(cfg(["title-distance"], **cfg63([d, d])), seed)
                p, b = probe(s), probe(base)
                # the label keeps the pad (10.8 pt) from the figure's edge, at least
                pad = 1.08 * 10 / 72
                assert p["xbox"][1] * p["size"][1] >= pad - 0.01 and p["ybox"][0] * p["size"][0] >= pad - 0.01
                assert p["size"] == b["size"] == s.spec.figsize
                assert s.geometry["size"] == base.geometry["size"] == list(s.image.size)
                for key in ("xlim", "ylim", "x_step", "y_step"):
                    assert s.geometry[key] == base.geometry[key]
                for key in ("xbox", "ybox", "xticks", "yticks"):
                    assert all(0 <= v <= 1 for v in p[key])
                assert gaps_pt(s) == pytest.approx((d, d), abs=1.0)
                got_w = (p["axes"][2] - p["axes"][0]) * p["size"][0]
                want_w = (b["axes"][2] - b["axes"][0]) * b["size"][0]
                got_h = (p["axes"][3] - p["axes"][1]) * p["size"][1]
                want_h = (b["axes"][3] - b["axes"][1]) * b["size"][1]
                if d <= 4:
                    assert p["axes"] == b["axes"]
                else:
                    assert 0 < got_w < want_w - 0.1 and 0 < got_h < want_h - 0.1
                assert all(abs(got - inches * s.spec.dpi) <= 1 for got, inches in zip(s.geometry["size"], p["size"]))


def test_the_distance_of_the_base_is_the_base_plot():
    base = make_plot(load(), 5)
    s = make_plot(load().only(["title-distance"]).set("title-distance", distance=[4, 4]), 5)
    assert s.geometry["size"] == base.geometry["size"]
    assert s.geometry["pos"] == pytest.approx(base.geometry["pos"], abs=1e-4)


def test_columns_follow_the_smaller_axes_and_points_are_on_ink():
    for d in (-0.1, 30, 60):
        for seed in range(4):
            cfg = load().only(["title-distance"]).set("title-distance", distance=[d, d]).set("base", noise="low")
            s = make_plot(cfg, seed)
            assert check_on_ink(s)
            g = s.geometry
            assert g["size"] == [s.image.size[0], s.image.size[1]]


def test_limits():
    with pytest.raises(PlotFailed, match="axis labels"):
        make_plot(load().only(["title-distance"]).set("title-distance", distance=1000), 0)
    for bad in ([5, 1], "far", [float("nan"), 1]):
        with pytest.raises(ConfigError):
            load().set("title-distance", distance=bad)
    for good in ([-30, -30], [100, 100]):
        s = make_plot(load().only(["title-distance"]).set("title-distance", distance=good), 0)
        assert s.runs["title-distance"].values["distance"] == [good[0]] * 2
