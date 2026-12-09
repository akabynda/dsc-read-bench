"""Item 61, title-along."""
import pytest

from dscgen import ConfigError, load, make_plot

from .test_mut_x_unit import check_on_ink, probe, probing

PLACES = ("start", "middle", "end")


def flush(box_low, box_high, axes_low, axes_high, place, tol):
    """The label's extent along its axis sits at the start, the middle or the end of the axis, within tol."""
    if place == "start":
        return abs(box_low - axes_low) < tol
    if place == "end":
        return abs(box_high - axes_high) < tol
    return abs((box_low + box_high) / 2 - (axes_low + axes_high) / 2) < tol


def check_places(s, x_place, y_place):
    p = probe(s)
    width, height = (v * p["dpi"] for v in p["size"])
    x0, y0, x1, y1 = p["axes"]
    assert flush(p["xbox"][0], p["xbox"][2], x0, x1, x_place, 2 / width), (x_place, p["xbox"], p["axes"])
    assert flush(p["ybox"][1], p["ybox"][3], y0, y1, y_place, 2 / height), (y_place, p["ybox"], p["axes"])


def test_each_label_sits_where_its_place_says():
    with probing() as cfg:
        seen = set()
        for seed in range(36):
            s = make_plot(cfg(["title-along"]), seed)
            x_place, y_place = s.runs["title-along"].values["place"]  # drawn for the x axis, then the y axis
            seen.add((x_place, y_place))
            check_places(s, x_place, y_place)
        assert len(seen) >= 7  # the two axes draw independently
        # narrowed: both the same
        for place in PLACES:
            s = make_plot(cfg(["title-along"], **{"title-along": {"place": [place]}}), 3)
            check_places(s, place, place)


def test_the_middle_is_the_base():
    cfg = load().only(["title-along"]).set("title-along", place=["middle"])
    assert make_plot(cfg, 4).output == make_plot(load(), 4).output


def test_the_text_and_the_rest_do_not_change():
    with probing() as cfg:
        for seed in range(4):
            s, base = make_plot(cfg(["title-along"]), seed), make_plot(cfg([]), seed)
            assert probe(s)["xlabel"] == probe(base)["xlabel"] and probe(s)["ylabel"] == probe(base)["ylabel"]


def test_points_on_ink():
    for place in PLACES:
        for seed in range(3):
            cfg = load().only(["title-along"]).set("title-along", place=[place]).set("base", noise="low")
            assert check_on_ink(make_plot(cfg, seed))


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        load().set("title-along", place=["left"])
