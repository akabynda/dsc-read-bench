"""Item 75, decimal-sign."""
import re

import pytest

from dscgen import ConfigError, load, make_plot

from .test_mut_unit_at_end import PROBE, probed, with_probe
from .test_points import check_scene

KEY = "decimal-sign"


def texts_of(probe):
    return [t for axes in probe.values() for name in ("x", "y") for t in axes[name]["texts"]]


def test_ticks_and_title_have_a_comma_and_nothing_else_changes():
    commas = 0
    with with_probe() as cfg:
        for seed in range(30):
            s, base = probed(cfg, [KEY], seed), probed(cfg, [], seed)
            ticks, base_ticks = texts_of(s.info["probe"]), texts_of(base.info["probe"])
            assert ticks == [t.replace(".", ",") for t in base_ticks]
            assert not any("." in t for t in ticks)
            commas += sum("," in t for t in ticks)
            assert s.title_text == base.title_text.replace(".", ",") and "." not in s.title_text
            assert s.geometry["xlim"] == base.geometry["xlim"] and s.geometry["y_step"] == base.geometry["y_step"]
    assert commas > 20  # many plots have fractional tick numbers


def test_a_text_written_through_the_scene_has_a_comma():
    s = make_plot(load().only([KEY]), 1)
    assert s.number(-2.345, 2) == "−2,35" and make_plot(load(), 1).number(-2.345, 2) == "−2.35"


def test_lists_in_the_title_are_separated_by_semicolons():
    cfg = load().only([KEY, "curve-count"]).set("curve-count", count=[3, 3])
    for seed in range(6):
        s = make_plot(cfg, seed)
        assert "." not in s.title_text and re.search(r"mass \d+(,\d+)?; ", s.title_text), s.title_text


def _big(scene, m):
    for c in scene.curves:
        c.y_map = (lambda old: lambda v: old(v) * 1.5e7)(c.y_map)


def test_every_axes_has_the_comma_the_offset_text_too():
    from dscgen import MUTATORS
    from dscgen.mutator import Mutator
    big = Mutator(9103, "test-big-numbers", "layout", {}, _big)
    with with_probe() as cfg:
        MUTATORS[big.key] = big
        try:
            cfg = cfg.update({"mutators": {big.key: {"on": False, "p": 1}}})
            cfg = cfg.only(["test-curves", "test-right-axis", "test-inset", big.key, KEY, PROBE.key]).set("test-curves", k=[2, 2])
            for seed in range(6):
                s = make_plot(cfg, seed)
                assert set(s.info["probe"]) == {"main", "right", "inset"}
                assert not any("." in t for t in texts_of(s.info["probe"]))
                assert all("." not in a["offset"] for a in s.info["probe"].values()) and "e" in s.geometry["y_offset_text"]
        finally:
            MUTATORS.pop(big.key, None)


def test_the_unit_step_and_the_comma_work_together():
    with with_probe() as cfg:
        for seed in range(8):
            x = probed(cfg, ["unit-at-end", KEY], seed).info["probe"]["main"]["x"]["texts"]
            assert x[-1].endswith((" °C", " K")) and not any("." in t for t in x)


def test_no_parameters_and_off_is_the_base_and_points_stay_on_the_ink():
    with pytest.raises(ConfigError, match="unknown settings"):
        load().set(KEY, sign=",")
    for seed in range(4):
        assert make_plot(load().only([KEY]).set(KEY, p=0), seed).output == make_plot(load(), seed).output
    cfg = load().only([KEY]).set("base", noise="low")
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(12)) == 12


def _write_at_layout(scene, m):
    scene.info["layout_text"] = scene.number(1.5, 1)


def _write_at_draw(scene, m):
    scene.info["draw_text"] = scene.number(2.25, 2)


def _custom_right(scene, m):
    from matplotlib.ticker import FuncFormatter
    scene.on("draw_curves", lambda scene, fig, axes: axes["right"].yaxis.set_major_formatter(
        FuncFormatter(lambda v, pos: f"<{v:.1f}>")))


def test_numbers_written_at_the_layout_and_the_draw_stage_have_the_comma():
    from dscgen import MUTATORS
    from dscgen.mutator import Mutator
    stand_ins = [Mutator(9105, "test-write-layout", "layout", {}, _write_at_layout),
                 Mutator(9106, "test-write-draw", "draw", {}, _write_at_draw)]
    with with_probe() as cfg:
        for m in stand_ins:
            MUTATORS[m.key] = m
        try:
            cfg = cfg.update({"mutators": {m.key: {"on": False, "p": 1} for m in stand_ins}})
            keys = [m.key for m in stand_ins]
            off = make_plot(cfg.only(keys), 1)
            on = make_plot(cfg.only(keys + [KEY]), 1)
        finally:
            for m in stand_ins:
                MUTATORS.pop(m.key, None)
    assert (off.info["layout_text"], off.info["draw_text"]) == ("1.5", "2.25")
    assert (on.info["layout_text"], on.info["draw_text"]) == ("1,5", "2,25")


def test_a_custom_formatter_on_another_axes_stays_with_the_comma():
    from dscgen import MUTATORS
    from dscgen.mutator import Mutator
    custom = Mutator(9107, "test-custom-right", "draw", {}, _custom_right)
    with with_probe() as cfg:
        MUTATORS[custom.key] = custom
        try:
            cfg = cfg.update({"mutators": {custom.key: {"on": False, "p": 1}}})
            cfg = cfg.only(["test-curves", "test-right-axis", custom.key, PROBE.key]).set("test-curves", k=[2, 2])
            off = make_plot(cfg, 3).info["probe"]["right"]["y"]["texts"]
            on = make_plot(cfg.only(list(cfg.on_keys()) + [KEY]), 3).info["probe"]["right"]["y"]["texts"]
        finally:
            MUTATORS.pop(custom.key, None)
    assert all(t.startswith("<") for t in off) and any("." in t for t in off)
    assert on == [t.replace(".", ",") for t in off]


def _near_thousand(scene, m):
    c = scene.curves[-1]
    c.y_map = (lambda old: lambda v: old(v) * 0.01 + 1001.25)(c.y_map)


def test_the_offset_text_of_a_right_axis_has_the_comma_too():
    from dscgen import MUTATORS
    from dscgen.mutator import Mutator
    shift = Mutator(9108, "test-near-thousand-2", "layout", {}, _near_thousand)
    seen = []
    with with_probe() as cfg:
        MUTATORS[shift.key] = shift
        try:
            cfg = cfg.update({"mutators": {shift.key: {"on": False, "p": 1}}})
            cfg = cfg.only(["test-curves", "test-right-axis", shift.key, PROBE.key]).set("test-curves", k=[2, 2])
            for seed in range(8):
                base = make_plot(cfg, seed).info["probe"]["right"]["offset"]
                if base:
                    s = make_plot(cfg.only(list(cfg.on_keys()) + [KEY]), seed)
                    seen.append((base, s.info["probe"]["right"]["offset"]))
        finally:
            MUTATORS.pop(shift.key, None)
    assert seen and all("." in a and b == a.replace(".", ",") and "," in b for a, b in seen), seen
