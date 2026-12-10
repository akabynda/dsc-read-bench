"""Item 61, title-along."""
import pytest

from dscgen import ConfigError, load, make_plot

from .helpers_labels import check_places, probe, probing
from .helpers_pixels import check_on_ink

PLACES = ("start", "middle", "end")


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
