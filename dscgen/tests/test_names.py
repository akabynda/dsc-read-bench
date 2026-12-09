"""The place of curve names: the legend by default, none, at the curves' start or end, or drawn by a mutator."""
import pytest

from dscgen import make_plot

from .helpers import with_test_mutators
from .test_texts import inside


def test_name_places():
    with with_test_mutators() as cfg:
        cfg = cfg.only(["test-curves", "test-names"]).set("test-curves", k=[3, 3])
        plots = {}
        for place in ("legend", "none", "start", "end", "custom"):
            plots[place] = [make_plot(cfg.set("test-names", place=place), seed) for seed in range(6)]
        for i in range(6):
            base = make_plot(cfg.only(["test-curves"]), i)
            assert plots["legend"][i].output == base.output  # the default is the plot as it was
            assert plots["legend"][i].info["legend"] == base.layout["legend"]
            names = [c.name for c in base.curves]
            for place in ("none", "start", "end", "custom"):
                assert not plots[place][i].info["legend"]
            assert plots["none"][i].info["texts"] == plots["custom"][i].info["texts"] == []
            assert plots["start"][i].info["texts"] == names == plots["end"][i].info["texts"]
            for place in ("start", "end"):  # inside the frame
                assert all(inside(box, plots[place][i].info["axes_box"]) for box in plots[place][i].info["name_boxes"])
            for place in ("legend", "start", "end"):  # each name belongs to its curve, the legend's too
                if plots[place][i].info["texts"] or plots[place][i].info["legend"]:
                    assert plots[place][i].info["owners"] == list(range(len(names)))


def test_unknown_place():
    with with_test_mutators() as cfg:
        s = make_plot(cfg, 1)
    s.spec.names = "sideways"
    from dscgen.draw import draw_names
    with pytest.raises(ValueError, match="unknown place of curve names"):
        draw_names(s, None)


def test_names_stay_inside_on_cooling_and_with_inverted_axes():
    with with_test_mutators() as cfg:
        on = ["test-curves", "test-names", "test-printed"]
        for place in ("start", "end"):
            for how in ("offset", "sign"):  # sign: the y axis inverted
                for cooling in ([], ["test-direction"]):  # the second curve recorded on cooling
                    c = cfg.only(on + cooling).set("test-curves", k=[2, 2]).set("test-names", place=place)
                    c = c.set("test-printed", how=how)
                    for seed in range(3):
                        s = make_plot(c, seed)
                        boxes = s.info["name_boxes"]
                        where = (place, how, cooling, seed)
                        assert len(boxes) == 2 and all(inside(b, s.info["axes_box"]) for b in boxes), where


def test_names_of_curves_ending_close_together_do_not_overlap():
    def overlap(a, b):
        return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
    moved = 0
    with with_test_mutators() as cfg:
        cfg = cfg.only(["test-curves", "test-names"]).set("test-curves", k=[6, 6])
        for place in ("start", "end"):
            for seed in range(6):
                s = make_plot(cfg.set("test-names", place=place), seed)
                boxes = s.info["name_boxes"]
                assert len(boxes) == 6
                assert not any(overlap(a, b) for i, a in enumerate(boxes) for b in boxes[i + 1:]), (place, seed)
                assert all(inside(b, s.info["axes_box"]) for b in boxes), (place, seed)
                moved += any(abs(abs(dy) - 4.0) > 1e-9 for dy in s.info["offsets"])  # moved off another curve's name
    assert moved  # the case arises
