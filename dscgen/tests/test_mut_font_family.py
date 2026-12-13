"""Item 109, font-family."""
import contextlib
import warnings

import pytest
from matplotlib import font_manager

from dscgen import MUTATORS, ConfigError, load, make_plot
from dscgen.mutator import Mutator
from dscgen.texts import GROUPS, text_beside_event, text_in_corner

FAMILIES = ("Arial", "Times New Roman", "Courier New", "DejaVu Sans")
GLYPHS = "ΔH 5 °C −3 ↑ ⇧"  # arrows, a hollow arrow, a degree and a minus sign, as notes and labels can hold


@contextlib.contextmanager
def probed(cfg):
    """cfg with a test mutator that puts texts of the groups "corner texts", "event texts" and "other" on the plot and
    notes, at draw_final after the others' hooks, the font family of every text of every group."""
    def place(scene, fig, axes):
        text_in_corner(scene, GLYPHS, "upper left")
        text_in_corner(scene, GLYPHS, "lower right", group="other")
        c = scene.curves[0]
        if c.drawn_events:
            text_beside_event(scene, c, c.drawn_events[0], GLYPHS)

    def read(scene, fig, axes):
        scene.info["families"] = {g: [(a.get_text(), a.get_fontfamily()) for a in scene.texts.artists(g)]
                                  for g in GROUPS}
        scene.info["title_family"] = axes["main"].title.get_fontfamily()

    def apply(scene, m):
        scene.on("draw_labels", place)
        scene.on("draw_final", read)
    probe = Mutator(9144, "probe-font-family", "draw", {}, apply)
    MUTATORS[probe.key] = probe
    try:
        yield cfg.update({"mutators": {probe.key: {"on": True, "p": 1}}})
    finally:
        MUTATORS.pop(probe.key, None)


def cfg_with(family):
    return load().only(["font-family"]).set("font-family", family=[family])


def test_the_listed_fonts_are_installed_here():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    assert set(FAMILIES) <= installed, set(FAMILIES) - installed


@pytest.mark.parametrize("family", FAMILIES)
def test_every_text_of_every_group_is_set_in_the_font(family):
    with probed(cfg_with(family).set("curve-count", count=[3, 3]).update({"mutators": {"curve-count": {"on": True}}})
               ) as cfg:
        shown = set()
        for seed in range(6):
            with warnings.catch_warnings():
                warnings.simplefilter("error")  # no missing glyph, no font that is not found
                s = make_plot(cfg, seed)
            assert s.runs["font-family"].values["family"] == [family]
            for group, texts in s.info["families"].items():
                for text, fam in texts:
                    assert fam[0] == family, (group, text, fam)
                    assert fam[1:] in ([], ["DejaVu Sans"])  # the glyph fallback
                if texts:
                    shown.add(group)
            assert s.info["title_family"][0] == family
        assert shown == set(GROUPS)  # a group with no text on the plots would go unchecked


@pytest.mark.parametrize("family", FAMILIES)
def test_the_font_is_the_installed_one(family):
    path = font_manager.findfont(font_manager.FontProperties(family=family), fallback_to_default=False)
    assert font_manager.FontProperties(fname=path).get_name() == family


def test_the_fonts_draw_differently():
    outputs = {family: make_plot(cfg_with(family), 2).output for family in FAMILIES}
    assert len(set(outputs.values())) == 4
    assert outputs["DejaVu Sans"] == make_plot(load(), 2).output  # DejaVu Sans is the base's own font


def test_a_font_that_is_not_installed_is_rejected_when_the_mutator_is_on(monkeypatch):
    monkeypatch.setattr(font_manager.fontManager, "ttflist",
                        [f for f in font_manager.fontManager.ttflist if f.name != "Times New Roman"])
    with pytest.raises(ConfigError, match=r"font not installed: \['Times New Roman'\]"):
        load().only(["font-family"])
    with pytest.raises(ConfigError, match="font not installed"):
        load().set("font-family", on=True)
    load().set("font-family", family=["Arial"], on=True)  # the others are fine
    load()  # off, the protocol loads whatever is installed


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        cfg_with("Comic Sans MS")
    with pytest.raises(ConfigError, match="non-empty list"):
        load().set("font-family", family=[])
