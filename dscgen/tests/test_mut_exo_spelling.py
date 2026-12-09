"""Item 84, exo-spelling."""
import pytest

from dscgen import ConfigError, load, make_plot

from .test_mut_exo_side import probe, probing
from .test_mut_x_unit import check_on_ink

WORDS = {"exo": "endo", "Exo": "Endo", "EXO": "ENDO", "exotherm": "endotherm", "Exothermic": "Endothermic"}


def test_the_word_and_its_endo_twin_are_spelled_alike():
    seen = set()
    with probing() as cfg:
        for word, twin in WORDS.items():
            for seed in range(10):
                s = make_plot(cfg(["exo-spelling", "exo-side"], **{"exo-spelling": {"word": [word]},
                                                                 "exo-side": {"named": ["both"]}}), seed)
                up = s.units.exo_up
                exo, endo = f"{word} {'up' if up else 'down'}", f"{twin} {'down' if up else 'up'}"
                assert probe(s)["ylabel"].endswith(f", {exo}, {endo}")
        for seed in range(40):
            s = make_plot(cfg(["exo-spelling"]), seed)
            (word,) = s.runs["exo-spelling"].values["word"]
            seen.add(word)
            assert probe(s)["ylabel"].endswith(f", {word} {'up' if s.units.exo_up else 'down'}")
    assert seen == set(WORDS)


def test_exo_is_the_base():
    cfg = load().only(["exo-spelling"]).set("exo-spelling", word=["exo"])
    assert make_plot(cfg, 6).output == make_plot(load(), 6).output


def test_points_on_ink():
    for word in WORDS:
        cfg = load().only(["exo-spelling"]).set("exo-spelling", word=[word]).set("base", noise="low")
        assert check_on_ink(make_plot(cfg, 2))


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        load().set("exo-spelling", word=["Exotherm"])
