"""The exo note from fields: side, spelling, form, place; the default is the base label's ", exo up"."""
import pytest

from dscgen import make_plot
from dscgen.draw import ExoNote

from .helpers import with_test_mutators


def test_note_text():
    assert ExoNote(True).text(90) == "exo up" and ExoNote(False).text(90) == "exo down"
    assert ExoNote(True, side="endo").text() == "endo down"
    assert ExoNote(False, side="both").text() == "exo down, endo up"
    assert ExoNote(True, words={"exo": "Exothermic", "endo": "Endo"}, side="both").text() == "Exothermic up, Endo down"
    assert ExoNote(True, form="thin arrow").text(0) == "exo ↑"
    assert ExoNote(True, form="thin arrow").text(90) == "exo →"  # a label read bottom to top
    assert ExoNote(True, form="thin arrow").text(270) == "exo ←"
    assert ExoNote(False, form="hollow arrow", side="endo").text(0) == "endo ⇧"
    assert ExoNote(True, form="sign").text(90) == "exo >" and ExoNote(True, form="sign").text(0) == "exo ^"
    assert ExoNote(False, form="thin arrow", with_word=False, side="both").text(0) == "↓"  # one mark, where exo goes
    with pytest.raises(ValueError, match="not one of"):
        ExoNote(True, form="wave").text()


def test_note_on_the_plot():
    with with_test_mutators() as cfg:
        cfg = cfg.only(["test-exo"])
        for seed in range(4):
            base = make_plot(cfg.only([]), seed)
            exo = base.spec.ylabel.exo
            assert exo in ("exo up", "exo down") and base.spec.exo.label_text == exo
            up = exo == "exo up"
            s = make_plot(cfg.set("test-exo", variant="label-arrow"), seed)
            assert s.info["ylabel"].endswith("exo →, endo ←" if up else "exo ←, endo →")
            s = make_plot(cfg.set("test-exo", variant="direct"), seed)
            assert s.info["ylabel"].endswith(", EXO ->")  # a text written into the label is kept
            for place, rotation in (("under", 0), ("inside", 0), ("along", 90), ("above", 0)):
                s = make_plot(cfg.set("test-exo", variant=place), seed)
                assert s.info["ylabel"] == s.spec.ylabel.text() and "exo" not in s.info["ylabel"]
                assert s.info["other"] == [(exo, rotation)], place
            s = make_plot(cfg.set("test-exo", variant="nowhere"), seed)
            assert "exo" not in s.info["ylabel"] and s.info["other"] == []
