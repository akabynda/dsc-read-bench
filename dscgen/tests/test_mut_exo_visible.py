"""Item 81, exo-visible."""
import pytest

from dscgen import ConfigError, load, make_plot

from .helpers_labels import probe, probing
from .helpers_pixels import check_on_ink

PLACES = ("label", "inside", "along", "under", "above", "nowhere")
TOL = 0.004  # figure fractions, about 4 px


def note(s):
    return "exo up" if s.units.exo_up else "exo down"


def test_the_note_stands_where_the_place_says():
    with probing() as cfg:
        for place in PLACES:
            for seed in range(8):
                s = make_plot(cfg(["exo-visible"], **{"exo-visible": {"place": [place]}}), seed)
                p = probe(s)
                x0, y0, x1, y1 = p["axes"]
                if place == "label":
                    assert p["ylabel"].endswith(f", {note(s)}") and p["other"] == []
                    continue
                assert note(s) not in p["ylabel"] and "exo" not in p["ylabel"]
                if place == "nowhere":
                    assert p["other"] == []
                    assert not any("exo" in t or "endo" in t for t in p["texts"])
                    continue
                (text, rotation), = p["other"]
                (bx0, by0, bx1, by1), = p["other_boxes"]
                assert text == note(s) and rotation == (90 if place == "along" else 0)
                if place == "inside":
                    assert x0 - TOL <= bx0 and bx1 <= x1 + TOL and y0 - TOL <= by0 and by1 <= y1 + TOL
                elif place == "along":
                    assert abs(bx0 - x0) < 0.02 and abs(by1 - y1) < 0.02  # from the top of the vertical axis
                elif place == "under":
                    assert by1 <= y0 and abs(bx1 - x1) < TOL  # under the horizontal axis, at its right end
                else:
                    assert by0 >= y1 - TOL and abs((bx0 + bx1) / 2 - x0) < 0.01  # above the top of the vertical axis


def test_the_note_is_in_one_place_only():
    with probing() as cfg:
        for seed in range(30):
            s = make_plot(cfg(["exo-visible"]), seed)
            p = probe(s)
            in_label = "exo" in p["ylabel"]
            assert in_label + len(p["other"]) == (0 if s.runs["exo-visible"].values["place"] == ["nowhere"] else 1)


def test_nowhere_removes_the_note_with_the_other_exo_items():
    with probing() as cfg:
        keys = ["exo-visible", "exo-side", "exo-spelling", "exo-arrow"]
        for seed in range(6):
            s = make_plot(cfg(keys, **{"exo-visible": {"place": ["nowhere"]}, "exo-side": {"named": ["both"]}}), seed)
            assert probe(s)["other"] == [] and not any(w in t.lower() for t in probe(s)["texts"]
                                                        for w in ("exo", "endo"))


def test_the_label_is_the_base():
    cfg = load().only(["exo-visible"]).set("exo-visible", place=["label"])
    assert make_plot(cfg, 7).output == make_plot(load(), 7).output


def test_points_on_ink():
    for place in PLACES:
        for seed in range(3):
            cfg = load().only(["exo-visible"]).set("exo-visible", place=[place]).set("base", noise="low")
            assert check_on_ink(make_plot(cfg, seed))


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        load().set("exo-visible", place=["right"])
