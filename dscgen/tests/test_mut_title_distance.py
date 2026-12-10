"""Item 63, title-distance."""
import pytest

from dscgen import ConfigError, load, make_plot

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
        for d in (-8.0, 0.0, 4.0, 11.5, 30.0):
            for seed in range(5):
                s = make_plot(cfg(["title-distance"], **cfg63([d, d])), seed)
                x_gap, y_gap = gaps_pt(s)
                assert x_gap == pytest.approx(d, abs=1.0) and y_gap == pytest.approx(d, abs=1.0), (d, x_gap, y_gap)
        s = make_plot(cfg(["title-distance"], **cfg63([-8, 30])), 2)
        x, y = s.runs["title-distance"].values["distance"]  # the axes draw independently
        assert x != y and -8 <= min(x, y) and max(x, y) <= 30
        x_gap, y_gap = gaps_pt(s)
        assert x_gap == pytest.approx(x, abs=1.0) and y_gap == pytest.approx(y, abs=1.0)


def test_a_negative_distance_overlaps_the_numbers():
    with probing() as cfg:
        s = make_plot(cfg(["title-distance"], **cfg63([-8, -8])), 3)
        p = probe(s)
        assert p["xbox"][3] > p["xticks"][1] and p["ybox"][2] > p["yticks"][0]  # label edge past the numbers' edge


def test_the_figure_grows_so_the_label_fits_and_the_axes_keep_their_size():
    with probing() as cfg:
        for seed in range(6):
            base = make_plot(cfg([]), seed)
            for d in (-8.0, 4.0, 30.0, 60.0):
                s = make_plot(cfg(["title-distance"], **cfg63([d, d])), seed)
                p, b = probe(s), probe(base)
                # the label keeps the pad (10.8 pt) from the figure's edge, at least
                pad = 1.08 * 10 / 72
                assert p["xbox"][1] * p["size"][1] >= pad - 0.01 and p["ybox"][0] * p["size"][0] >= pad - 0.01
                # the axes keep the base's size in inches
                got_w = (p["axes"][2] - p["axes"][0]) * p["size"][0]
                want_w = (b["axes"][2] - b["axes"][0]) * b["size"][0]
                got_h = (p["axes"][3] - p["axes"][1]) * p["size"][1]
                want_h = (b["axes"][3] - b["axes"][1]) * b["size"][1]
                assert got_w == pytest.approx(want_w, abs=0.02) and got_h == pytest.approx(want_h, abs=0.02)
                if d <= 4:
                    assert p["size"] == pytest.approx(b["size"], abs=0.01)  # nothing to make room for
                else:
                    assert p["size"][0] > b["size"][0] + 0.1 and p["size"][1] > b["size"][1] + 0.1
                assert all(abs(got - inches * s.spec.dpi) <= 1 for got, inches in zip(s.geometry["size"], p["size"]))


def test_the_distance_of_the_base_is_the_base_plot():
    base = make_plot(load(), 5)
    s = make_plot(load().only(["title-distance"]).set("title-distance", distance=[4, 4]), 5)
    assert s.geometry["size"] == base.geometry["size"]
    assert s.geometry["pos"] == pytest.approx(base.geometry["pos"], abs=1e-4)


def test_columns_follow_the_grown_figure_and_points_are_on_ink():
    for d in (-8, 30, 60):
        for seed in range(4):
            cfg = load().only(["title-distance"]).set("title-distance", distance=[d, d]).set("base", noise="low")
            s = make_plot(cfg, seed)
            assert check_on_ink(s)
            g = s.geometry
            assert g["size"] == [s.image.size[0], s.image.size[1]]


def test_limits():
    for bad in ([5, 1], "far", [float("nan"), 1]):
        with pytest.raises(ConfigError):
            load().set("title-distance", distance=bad)
    for good in ([-30, -30], [100, 100]):
        s = make_plot(load().only(["title-distance"]).set("title-distance", distance=good), 0)
        assert s.runs["title-distance"].values["distance"] == [good[0]] * 2
