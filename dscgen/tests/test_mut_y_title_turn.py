"""Item 62, y-title-turn."""
import pytest

from dscgen import ConfigError, load, make_plot

from .test_mut_title_along import check_places
from .test_mut_x_unit import check_on_ink, probe, probing

TURNS = {"bottom to top": 90, "top to bottom": 270, "horizontal": 0}


def test_the_drawn_label_runs_as_chosen_and_stays_clear_of_the_numbers():
    with probing() as cfg:
        for turn, rotation in TURNS.items():
            for seed in range(12):
                s = make_plot(cfg(["y-title-turn"], **{"y-title-turn": {"turn": [turn]}}), seed)
                p = probe(s)
                assert p["yrotation"] == rotation
                exo = "exo up" if s.units.exo_up else "exo down"
                text = p["ylabel"].replace(",\n", ", ").replace("\n", " ")
                assert text == f"Heat flow ({s.units.y_unit}), {exo}"
                assert ("\n" in p["ylabel"]) == (rotation == 0)  # only a horizontal label is broken into lines
                assert max(len(line) for line in p["ylabel"].split("\n")) <= 12 or rotation != 0
                if p["yticks"] is not None:
                    assert p["ybox"][2] <= p["yticks"][0] + 0.002, (turn, p["ybox"], p["yticks"])  # beside the numbers
                assert p["ybox"][0] >= -0.001  # inside the figure
                x0, y0, x1, y1 = p["axes"]
                assert y0 - 0.002 <= p["ybox"][1] and p["ybox"][3] <= y1 + 0.002 or rotation == 0


def test_the_exo_mark_turns_with_the_label():
    glyphs = {90: ("→", "←"), 270: ("←", "→"), 0: ("↑", "↓")}
    with probing() as cfg:
        for turn, rotation in TURNS.items():
            for seed in range(8):
                s = make_plot(cfg(["y-title-turn", "exo-arrow"], **{"y-title-turn": {"turn": [turn]},
                                                                  "exo-arrow": {"form": ["thin arrow"],
                                                                                "with_word": ["with word"]}}), seed)
                up, down = glyphs[rotation]
                assert probe(s)["ylabel"].endswith(f"exo {up if s.units.exo_up else down}"), (turn, probe(s)["ylabel"])


def test_with_the_place_along_the_axis_for_each_way():
    with probing() as cfg:
        for turn in TURNS:
            for place in ("start", "middle", "end"):
                s = make_plot(cfg(["y-title-turn", "title-along"], **{"y-title-turn": {"turn": [turn]},
                                                                    "title-along": {"place": [place]}}), 6)
                check_places(s, place, place)


def test_the_default_way_is_the_base():
    cfg = load().only(["y-title-turn"]).set("y-title-turn", turn=["bottom to top"])
    assert make_plot(cfg, 2).output == make_plot(load(), 2).output


def test_points_on_ink():
    for turn in TURNS:
        for seed in range(3):
            cfg = load().only(["y-title-turn"]).set("y-title-turn", turn=[turn]).set("base", noise="low")
            assert check_on_ink(make_plot(cfg, seed))


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        load().set("y-title-turn", turn=["diagonal"])
