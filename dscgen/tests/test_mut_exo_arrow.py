"""Item 85, exo-arrow."""
import pytest

from dscgen import ConfigError, load, make_plot

from .helpers_labels import probe, probing
from .helpers_pixels import check_on_ink

# the marks of an up and a down note in a label read bottom to top, and in a horizontal text
GLYPHS = {"thin arrow": {90: ("→", "←"), 0: ("↑", "↓")}, "hollow arrow": {90: ("⇨", "⇦"), 0: ("⇧", "⇩")},
          "sign": {90: (">", "<"), 0: ("^", "v")}}


def test_the_mark_and_the_word_in_the_drawn_label():
    with probing() as cfg:
        for form, marks in GLYPHS.items():
            for with_word in ("with word", "without word"):
                for seed in range(10):
                    s = make_plot(cfg(["exo-arrow"], **{"exo-arrow": {"form": [form], "with_word": [with_word]}}),
                                  seed)
                    up = marks[90][0] if s.units.exo_up else marks[90][1]
                    label = probe(s)["ylabel"]
                    # the mark is where heat is given off: up on an exo-up plot (→ in a label read bottom to top)
                    worded = with_word == "with word" or form == "sign"  # a sign never stands without the word
                    assert label.endswith(f"exo {up}" if worded else f", {up}"), (form, label)
                    assert ("up" in label.split(",")[-1] or "down" in label.split(",")[-1]) is False


def test_words_up_and_down_are_the_base_and_the_word_choice_is_drawn_for_arrows_only():
    with probing() as cfg:
        s = make_plot(cfg(["exo-arrow"], **{"exo-arrow": {"form": ["word"]}}), 3)
        assert probe(s)["ylabel"].endswith(f"exo {'up' if s.units.exo_up else 'down'}")
        assert "with_word" not in s.runs["exo-arrow"].values
        for form in ("thin arrow", "hollow arrow"):
            s = make_plot(cfg(["exo-arrow"], **{"exo-arrow": {"form": [form]}}), 3)
            assert "with_word" in s.runs["exo-arrow"].values
        s = make_plot(cfg(["exo-arrow"], **{"exo-arrow": {"form": ["sign"], "with_word": ["without word"]}}), 3)
        assert "with_word" not in s.runs["exo-arrow"].values and probe(s)["ylabel"].endswith(
            f"exo {'>' if s.units.exo_up else '<'}")
    base = load().only(["exo-arrow"]).set("exo-arrow", form=["word"])
    assert make_plot(base, 3).output == make_plot(load(), 3).output


def test_the_mark_follows_the_way_the_text_runs():
    with probing() as cfg:
        for place, rotation in (("under", 0), ("inside", 0), ("along", 90), ("above", 0)):
            for form, marks in GLYPHS.items():
                s = make_plot(cfg(["exo-arrow", "exo-visible"], **{"exo-arrow": {"form": [form],
                                                                              "with_word": ["with word"]},
                                                                 "exo-visible": {"place": [place]}}), 2)
                (text, turn), = probe(s)["other"]
                assert turn == rotation
                assert text == f"exo {marks[rotation][0 if s.units.exo_up else 1]}", (place, form, text)


def test_points_on_ink():
    for form in GLYPHS:
        cfg = load().only(["exo-arrow"]).set("exo-arrow", form=[form]).set("base", noise="low")
        assert check_on_ink(make_plot(cfg, 1))


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        load().set("exo-arrow", form=["bold arrow"])
    with pytest.raises(ConfigError, match="not among the options"):
        load().set("exo-arrow", with_word=["maybe"])
