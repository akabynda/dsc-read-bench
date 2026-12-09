"""Item 147, letter-case; and the label items 46 to 147 all on together with event-number and curve-count."""
import re

import numpy as np
import pytest

from dscgen import PlotFailed, load, make_plot

from .test_mut_x_unit import check_on_ink, label_rows, probe, probing

LABEL_ITEMS = ["x-unit", "y-unit", "x-name", "y-title-visible", "unit-separator", "title-along", "y-title-turn",
               "title-distance", "exo-visible", "exo-side", "exo-spelling", "exo-arrow", "letter-case"]


def capitals(text, keep):
    """The base text with its words in capitals; the units and symbols in keep, and the marks ^ and v of a sign, as
    they were."""
    pattern = "(" + "|".join(re.escape(k) for k in keep) + r"|(?<![A-Za-z])[v^](?![A-Za-z]))"
    return "".join(p if i % 2 else p.upper() for i, p in enumerate(re.split(pattern, text)))


def test_the_words_of_the_labels_are_capitals_and_units_stay():
    with probing() as cfg:
        for seed in range(30):
            s = make_plot(cfg(["letter-case"]), seed)
            p, b = probe(s), probe(make_plot(cfg([]), seed))
            assert p["xlabel"] == f"TEMPERATURE ({s.units.x_unit})"
            assert p["ylabel"] == f"HEAT FLOW ({s.units.y_unit}), {'EXO UP' if s.units.exo_up else 'EXO DOWN'}"
            assert p["xlabel"] == capitals(b["xlabel"], [s.units.x_unit])
            assert p["ylabel"] == capitals(b["ylabel"], [s.units.y_unit])


def test_with_other_names_units_separators_and_notes():
    with probing() as cfg:
        keys = ["letter-case", "x-name", "y-name", "unit-separator", "y-unit", "exo-spelling", "exo-side", "exo-arrow"]
        for seed in range(40):
            s = make_plot(cfg(keys), seed)
            off = make_plot(cfg(keys).update({"mutators": {"letter-case": {"on": False}}}), seed)
            p, b = probe(s), probe(off)
            units = [s.units.x_unit, s.units.y_unit, "dq/dt"]
            assert p["xlabel"] == capitals(b["xlabel"], units), (p["xlabel"], b["xlabel"])
            assert p["ylabel"] == capitals(b["ylabel"], units).replace("EXO ^", "exo ^").replace(" V", " v"), \
                (p["ylabel"], b["ylabel"])
            assert s.units.x_unit in p["xlabel"] and s.units.y_unit in p["ylabel"]
            tick_texts = [t for t in p["texts"] if t not in (p["xlabel"], p["ylabel"])]
            assert tick_texts == [t for t in b["texts"] if t not in (b["xlabel"], b["ylabel"])]  # nothing else changes


def test_the_note_in_capitals_wherever_it_stands_and_signs_keep_their_case():
    with probing() as cfg:
        for place in ("inside", "along", "under", "above"):
            s = make_plot(cfg(["letter-case", "exo-visible"], **{"exo-visible": {"place": [place]}}), 3)
            (text, _), = probe(s)["other"]
            assert text == ("EXO UP" if s.units.exo_up else "EXO DOWN")
        s = make_plot(cfg(["letter-case", "exo-visible", "exo-arrow"], **{"exo-visible": {"place": ["inside"]},
                                                                         "exo-arrow": {"form": ["sign"],
                                                                                       "with_word": ["with word"]}}), 3)
        (text, _), = probe(s)["other"]
        assert text == ("EXO ^" if s.units.exo_up else "EXO v")
        s = make_plot(cfg(["letter-case", "exo-arrow", "y-title-turn"], **{"exo-arrow": {"form": ["thin arrow"],
                                                                                       "with_word": ["with word"]},
                                                                         "y-title-turn": {"turn": ["horizontal"]}}), 3)
        assert probe(s)["ylabel"].replace("\n", " ").endswith("EXO ↑" if s.units.exo_up else "EXO ↓")


def test_a_sign_keeps_its_marks_in_a_horizontal_note():
    """exo down, both sides, a sign with its word: "EXO v, ENDO ^", not "EXO V, ENDO ^"."""
    with probing() as cfg:
        keys = ["letter-case", "exo-visible", "exo-side", "exo-arrow"]
        sets = {"exo-visible": {"place": ["inside"]}, "exo-side": {"named": ["both"]}, "exo-arrow": {"form": ["sign"]}}
        seen = set()
        for seed in range(12):
            s = make_plot(cfg(keys, **sets), seed)
            (text, turn), = probe(s)["other"]
            assert turn == 0
            seen.add(text)
            assert text == ("EXO ^, ENDO v" if s.units.exo_up else "EXO v, ENDO ^")
        assert len(seen) == 2


def test_symbols_stay_with_the_units():
    with probing() as cfg:
        s = make_plot(cfg(["letter-case", "y-name", "y-unit", "x-name"],
                          **{"y-name": {"name": ["dq/dt"]}, "y-unit": {"unit": ["mW"]}, "x-name": {"name": ["T"]}}), 2)
        assert probe(s)["ylabel"] == f"dq/dt (mW), {'EXO UP' if s.units.exo_up else 'EXO DOWN'}"
        assert probe(s)["xlabel"] == f"T ({s.units.x_unit})"
        s = make_plot(cfg(["letter-case", "y-name"], **{"y-name": {"name": ["Normalized heat flow"]}}), 2)
        assert probe(s)["ylabel"].startswith("NORMALIZED HEAT FLOW (")


def test_a_name_in_capitals_and_the_fields_as_they_are():
    s = make_plot(load().only(["letter-case", "x-name"]).set("x-name", name=["Temp."]), 1)
    assert s.spec.xlabel.text() == "TEMP. (" + s.units.x_unit + ")"
    assert s.spec.xlabel.template == "{name} ({unit})"  # fields are not capitalised, only words


def test_points_on_ink():
    for seed in range(5):
        assert check_on_ink(make_plot(load().only(["letter-case"]).set("base", noise="low"), seed))


def test_the_label_items_together_with_event_number_and_curve_count():
    """All thirteen on, with several events and curves: plots are made (or fail by PlotFailed), points are on ink, and
    the label columns agree with what is drawn: the unit columns with the label, the point places with the limits."""
    cfg = load().only(LABEL_ITEMS + ["event-number", "curve-count"]).set("event-number", count=[1, 3])
    cfg = cfg.set("curve-count", count=[1, 3])
    made = failed = 0
    seen_units = set()
    for seed in range(30):
        try:
            s = make_plot(cfg, 700 + seed)
        except PlotFailed:
            failed += 1
            continue
        made += 1
        check_on_ink(s)
        seen_units.add((s.units.x_unit, s.units.y_unit))
        for r in label_rows(s):
            assert (r["x_unit"], r["y_unit"]) == (s.units.x_unit, s.units.y_unit)
            kind = "peak" if r["peak_C"] is not None else "tg"
            at = (r["peak_C"] if kind == "peak" else r["tg_C"]) + (273.15 if r["x_unit"] == "K" else 0)
            width = r["box_tr_x"] - r["box_tl_x"]
            height = r["box_bl_y"] - r["box_tl_y"]
            assert (r[f"{kind}_x"] - r["box_tl_x"]) / width == pytest.approx((at - r["xlim0"]) / (r["xlim1"] - r["xlim0"]),
                                                                           abs=2 / width)
            assert (r["box_bl_y"] - r[f"{kind}_y"]) / height == pytest.approx(
                (r["event_y"] - r["ylim0"]) / (r["ylim1"] - r["ylim0"]), abs=2 / height)
    assert made >= 20 and failed <= 10
    assert len(seen_units) >= 4
