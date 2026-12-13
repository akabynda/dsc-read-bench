"""Item 111, font-weight."""
import contextlib

import pytest
from matplotlib.font_manager import weight_dict

from dscgen import MUTATORS, ConfigError, load, make_plot
from dscgen.mutator import Mutator
from dscgen.texts import GROUPS, text_beside_event, text_in_corner

OPTIONS = ("axis labels", "tick numbers", "curve names")


@contextlib.contextmanager
def probed(cfg):
    """cfg with a test mutator that puts texts of the groups "corner texts", "event texts" and "other" on the plot and
    notes, at draw_final after the others' hooks, the numeric weights of the texts of each group."""
    def place(scene, fig, axes):
        text_in_corner(scene, "corner", "upper left")
        text_in_corner(scene, "other", "lower right", group="other")
        c = scene.curves[0]
        if c.drawn_events:
            text_beside_event(scene, c, c.drawn_events[0], "event")

    def read(scene, fig, axes):
        scene.info["weights"] = {g: {weight_dict.get(a.get_fontweight(), a.get_fontweight())
                                     for a in scene.texts.artists(g) if a.get_text()} for g in GROUPS}

    def apply(scene, m):
        scene.on("draw_labels", place)
        scene.on("draw_final", read)
    probe = Mutator(9146, "probe-font-weight", "draw", {}, apply)
    MUTATORS[probe.key] = probe
    try:
        yield cfg.update({"mutators": {probe.key: {"on": True, "p": 1}}})
    finally:
        MUTATORS.pop(probe.key, None)


def cfg_with(groups):
    return load().only(["font-weight", "curve-count"]).set("font-weight", groups=groups).set("curve-count",
                                                                                              count=[3, 3])


def test_the_drawn_groups_are_bold_and_the_others_regular():
    with probed(cfg_with(list(OPTIONS))) as cfg:
        subsets = set()
        for seed in range(24):
            s = make_plot(cfg, seed)
            (bold,) = s.runs["font-weight"].values["groups"]
            assert bold and set(bold) <= set(OPTIONS)
            subsets.add(tuple(bold))
            for group, weights in s.info["weights"].items():
                if group == "curve names" and not s.layout["legend"]:
                    assert not weights  # no legend, no names to look at
                else:
                    assert weights == ({700} if group in bold else {400}), (seed, group)  # the rest stays regular
        assert len(subsets) >= 5  # of the seven non-empty subsets


@pytest.mark.parametrize("group", OPTIONS)
def test_one_group_alone(group):
    with probed(cfg_with([group])) as cfg:
        for seed in range(4):
            s = make_plot(cfg, seed)
            assert s.runs["font-weight"].values["groups"] == [[group]]
            for g, weights in s.info["weights"].items():
                assert weights <= ({700} if g == group else {400}), (g, seed)
            assert s.info["weights"][group] == ({700} if group != "curve names" or s.layout["legend"] else set())


def test_bold_ticks_change_the_picture():
    bold = load().only(["font-weight"]).set("font-weight", groups=["tick numbers"])
    for seed in range(3):
        assert make_plot(bold, seed).output != make_plot(load(), seed).output


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        cfg_with(["title"])
    with pytest.raises(ConfigError, match="non-empty list"):
        cfg_with([])
