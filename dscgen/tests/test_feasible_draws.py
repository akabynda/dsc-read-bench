"""Combinations with both feasible and infeasible values in the requested interval."""
import math

import pytest

from dscgen import PlotFailed, load, make_plot
from dscgen.mutators.second_quantity import REACH


def restriction(scene, key, name):
    return next(e for e in scene.rules.record()["constraints"] if (e["owner"], e["parameter"]) == (key, name))


def test_mass_reserves_each_remaining_minimum_before_drawing():
    cfg = load().only(["second-quantity"]).set("second-quantity", count=[5, 90], width=[0.102, 0.9])
    s = make_plot(cfg, 4)
    values = s.runs["second-quantity"].values
    assert values["count"] == [5]
    assert len(values["width"]) == 5 and min(values["width"]) >= 0.102
    assert 2 * REACH * sum(values["width"]) < 1
    assert restriction(s, "second-quantity", "count")["effective"] == [5, 5]
    assert restriction(s, "second-quantity", "width")["effective"][1] == pytest.approx(1 / (2 * REACH) - 4 * 0.102)


def test_breaks_and_both_cuts_reserve_space_on_the_recorded_grid():
    cfg = (load().only(["line-breaks", "curve-left-end", "record-step", "peak-width"])
           .set("base", event="melting").set("peak-width", width=0.02)
           .set("curve-left-end", shift=[0.55, 1]).set("record-step", step=0.4)
           .set("line-breaks", number=[1, 2], length=[0.4, 0.49]))
    s = make_plot(cfg, 4)
    c, = s.curves
    available = c.T[-1] - c.T[0]
    v = s.runs["line-breaks"].values
    assert sum(v["length"]) * s.window.width < available
    assert restriction(s, "curve-left-end", "shift")["scope"]["curve"] == 0
    assert restriction(s, "line-breaks", "number")["effective"] == [1, 1]
    assert restriction(s, "line-breaks", "length")["effective"][1] == pytest.approx(available / s.window.width)


def test_record_step_uses_actual_width_and_point_limit(monkeypatch):
    from dscgen.mutators import record_step
    monkeypatch.setattr(record_step, "MAX_POINTS", 21)
    cfg = (load().only(["record-step", "peak-width"]).set("base", event="melting")
           .set("peak-width", width=0.1).set("record-step", step=[0.00001, 0.5]))
    s = make_plot(cfg, 2)
    assert len(s.curves[0].T) == 21
    low, high = restriction(s, "record-step", "step")["effective"]
    assert low == pytest.approx(10 / 21) and high == 0.5
    with pytest.raises(PlotFailed):
        record_step.record_grid(0, 100, math.nextafter(low, 0) * 10)


def test_name_kind_has_enough_distinct_values():
    cfg = (load().only(["curve-count", "name-text"]).set("curve-count", count=4)
           .update({"words": {"substances": ["PET"]}})
           .set("name-text", kind=["number", "composition", "time", "substance"], numbers=[2, 4]))
    s = make_plot(cfg, 1)
    assert s.runs["name-text"].values["kind"] == ["number"]
    assert [c.name for c in s.curves] == list("1234")


def test_caption_and_neighbour_use_the_actual_text_and_current_image():
    cfg = (load().only(["caption", "neighbour"]).update({"words": {"substances": ["PET"]}})
           .set("caption", template="Figure {n}. DSC thermogram of {substance}.", number=1, lines=[27, 1500])
           .set("neighbour", picture="grainy field", side="bottom", size=[0.00001, 0.0006]))
    s = make_plot(cfg, 1)
    assert s.runs["caption"].values["lines"] == [27]
    assert restriction(s, "caption", "lines")["effective"] == [27, 27]
    low = restriction(s, "neighbour", "size")["effective"][0]
    assert round(low * (s.image.size[1] - 1)) == 1
    assert round(math.nextafter(low, 0) * (s.image.size[1] - 1)) == 0


def test_caption_reserves_digits_and_distinct_substances_for_fixed_line_count():
    from dscgen.mutators.caption import TEMPLATES
    expected = "Fig. 10. DSC curves of PET and ABS."
    n = len("".join(expected.split()))
    cfg = (load().only(["caption"]).update({"words": {"substances": ["X", "PET", "ABS"]}})
           .set("caption", number=[1, 10], lines=n, template=TEMPLATES[1]))
    s = make_plot(cfg, 0)
    values = s.runs["caption"].values
    assert values["number"] == [10] and set(values["substances"][0]) == {"PET", "ABS"}
    assert len(values["text"][0]) == n


def test_neighbour_excludes_sides_with_no_nonzero_size():
    cfg = (load().only(["neighbour"]).set("neighbour", picture="grainy field", side=["right", "top"],
                                          size=0.0005))
    s = make_plot(cfg, 1080004)
    assert s.runs["neighbour"].values["available_sides"] == [["right"]]
    assert s.runs["neighbour"].values["side"] == ["right"]


def test_margins_leave_at_least_one_pixel_in_each_dimension():
    cfg = load().only(["page-margins"]).set("page-margins", margin=[-0.49999, -0.4991])
    s = make_plot(cfg, 3)
    assert min(s.image.size) >= 1
    assert restriction(s, "page-margins", "margin")["effective"][0] > -0.49999


def test_temperature_ranges_use_the_warmest_middle_and_smallest_margin():
    cfg = (load().only(["range-place", "range-width", "x-margin"]).set("range-place", middle=[-272, -250])
           .set("range-width", width=[36, 200]).set("x-margin", margin=[0.1, 3]))
    s = make_plot(cfg, 2)
    assert s.window.start > -273 and min(s.geometry["xlim"]) >= s.units.x(-273.15)
    assert restriction(s, "range-width", "width")["effective"][1] == pytest.approx(38.5, abs=0.2)
    assert restriction(s, "range-place", "middle")["effective"][0] > -272
    assert restriction(s, "x-margin", "margin")["effective"][1] < 3


def test_width_uses_the_same_base_event_and_scaled_offset():
    cfg = load().only(["range-width"]).set("range-width", width=[100, 2000])
    s, b = make_plot(cfg, 0), make_plot(load(), 0)
    center = b.curves[0].events[0].center
    assert s.window.mid == pytest.approx(center + (b.window.mid - center) * s.window.width / 100)
    assert restriction(s, "range-width", "width")["effective"][1] < 2000
    assert s.window.start > -273 and min(s.geometry["xlim"]) >= s.units.x(-273.15)


@pytest.mark.parametrize("p", [0, 1])
def test_only_applied_panel_letters_bound_both_grid_dimensions(p):
    from dscgen import MUTATORS
    from dscgen.mutator import MutatorRun
    from dscgen.mutators.panels import draw_grid
    from dscgen.scene import Scene

    cfg = (load().only(["panels", "panel-letter"]).set("panels", rows=[2, 20], cols=[13, 30])
           .set("panel-letter", p=p))
    s = Scene(cfg, 7)
    for key in ("panels", "panel-letter"):
        s.runs[key] = MutatorRun(MUTATORS[key], cfg.mutators[key], s.seed)
    rows, cols = draw_grid(s.runs["panels"], s)
    if p:
        assert (rows, cols) == (2, 13)
        assert restriction(s, "panels", "rows")["effective"] == [2, 2]
        assert restriction(s, "panels", "cols")["effective"] == [13, 13]
    else:
        assert rows * cols > 26 and not s.rules.record()["constraints"]
