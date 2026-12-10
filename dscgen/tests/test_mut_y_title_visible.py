"""Item 56, y-title-visible."""
import pytest

from dscgen import ConfigError, load, make_plot

from .helpers_labels import probe, probing
from .helpers_pixels import check_on_ink

SHOWN = ("name and unit", "name only", "nothing")


def exo_text(s):
    return "exo up" if s.units.exo_up else "exo down"


def test_the_drawn_label_by_option():
    with probing() as cfg:
        for shown in SHOWN:
            for seed in range(10):
                s = make_plot(cfg(["y-title-visible"], **{"y-title-visible": {"shown": [shown]}}), seed)
                name, unit, exo = "Heat flow", s.units.y_unit, exo_text(s)
                assert probe(s)["ylabel"] == {"name and unit": f"{name} ({unit}), {exo}",
                                              "name only": f"{name}, {exo}", "nothing": exo}[shown]
                assert probe(s)["xlabel"] == f"Temperature ({s.units.x_unit})"


def test_the_exo_note_stays_where_the_label_was_or_goes_with_its_place():
    with probing() as cfg:
        for seed in range(6):
            s = make_plot(cfg(["y-title-visible", "exo-visible"], **{"y-title-visible": {"shown": ["nothing"]},
                                                                    "exo-visible": {"place": ["under"]}}), seed)
            assert probe(s)["ylabel"] == "" and probe(s)["other"] == [(exo_text(s), 0)]
            s = make_plot(cfg(["y-title-visible", "exo-visible"], **{"y-title-visible": {"shown": ["nothing"]},
                                                                    "exo-visible": {"place": ["nowhere"]}}), seed)
            assert probe(s)["ylabel"] == "" and probe(s)["other"] == []
            assert not any("exo" in t for t in probe(s)["texts"])


def test_the_units_column_keeps_the_plot_unit_and_the_label_column_says_what_is_drawn():
    from .helpers_labels import label_rows
    for shown in SHOWN:
        s = make_plot(load().only(["y-title-visible"]).set("y-title-visible", shown=[shown]), 4)
        (r,) = label_rows(s)
        assert r["y_unit"] == s.units.y_unit and r["x_unit"] == s.units.x_unit and r["y_label_shows"] == shown
    (r,) = label_rows(make_plot(load(), 4))
    assert r["y_label_shows"] in (None, "")


def test_points_on_ink():
    for shown in SHOWN:
        for seed in range(3):
            cfg = load().only(["y-title-visible"]).set("y-title-visible", shown=[shown]).set("base", noise="low")
            assert check_on_ink(make_plot(cfg, seed))


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        load().set("y-title-visible", shown=["unit only"])
