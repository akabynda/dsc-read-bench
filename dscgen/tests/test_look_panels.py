"""The ten look mutators (136-149) are shared by the panels of a figure: each draws the same values in every panel and
every panel is drawn as the values say."""
import contextlib

import pytest
from matplotlib.colors import to_hex
from matplotlib.font_manager import weight_dict

from dscgen import MUTATORS, load, make_plot
from dscgen.mutator import Mutator
from dscgen.texts import GROUPS

LOOK = ("frame-sides", "axis-thickness", "axis-color", "grid-lines", "grid-style", "font-family", "font-size",
        "font-weight", "italic", "proportions")
KEEP = {"all four": {"left", "right", "top", "bottom"}, "left and bottom": {"left", "bottom"}, "bottom only": {"bottom"}}
COLORS = {"black": "#000000", "dark gray": "#404040", "light gray": "#b0b0b0", "blue": "#1a3fc4"}
PAINTED = {"whole frame": {"left", "right", "top", "bottom"}, "top and right only": {"right", "top"}}
LINES = {"none": (False, False), "vertical": (True, False), "horizontal": (False, True), "both": (True, True)}
DASH = {"solid": "-", "dashed": "--", "dotted": ":"}
SIZED = (("axis labels",), ("tick numbers",), ("curve names",), ("title",), ("event texts", "corner texts", "other"))


@contextlib.contextmanager
def with_panels(cfg):
    """cfg with a stand-in mutator that makes the figure 2 by 2 panels, and a probe that notes, at each panel's
    draw_final, what its axes and texts look like."""
    def grid(scene, m):
        scene.grid = (2, 2)

    def read(scene, fig, axes):
        ax = axes["main"]
        texts = {g: [t for t in scene.texts.artists(g) if t.get_text()] for g in GROUPS}
        scene.info["look"] = {
            "spines": {s: (sp.get_visible(), sp.get_linewidth(), to_hex(sp.get_edgecolor()))
                       for s, sp in ax.spines.items()},
            "grid": [(any(g.get_visible() for g in axis.get_gridlines()),
                      [(g.get_linestyle(), g.get_alpha(), to_hex(g.get_color())) for g in axis.get_gridlines()
                       if g.get_visible()][:1]) for axis in (ax.xaxis, ax.yaxis)],
            "family": {g: {t.get_fontfamily()[0] for t in ts} for g, ts in texts.items()},
            "size": {g: {t.get_fontsize() for t in ts} for g, ts in texts.items()},
            "weight": {g: {weight_dict.get(t.get_fontweight(), t.get_fontweight()) for t in ts}
                       for g, ts in texts.items()},
            "style": {g: {t.get_fontstyle() for t in ts} for g, ts in texts.items()}}

    extras = [Mutator(9150, "stand-in-panels", "draw", {}, grid),
              Mutator(9151, "probe-look", "draw", {}, lambda scene, m: scene.on("draw_final", read))]
    for m in extras:
        MUTATORS[m.key] = m
    try:
        yield cfg.update({"mutators": {m.key: {"on": True, "p": 1} for m in extras}})
    finally:
        for m in extras:
            MUTATORS.pop(m.key, None)


def check_panel(panel, values):
    """The panel's drawn look against the values every panel drew."""
    look, v = panel.info["look"], values
    if "frame-sides" in v:
        assert {s for s, (vis, _, _) in look["spines"].items() if vis} == KEEP[v["frame-sides"]["sides"][0]]
    if "axis-thickness" in v:
        assert all(lw == pytest.approx(v["axis-thickness"]["width"][0]) for _, lw, _ in look["spines"].values())
    if "axis-color" in v:
        color, part = COLORS[v["axis-color"]["color"][0]], PAINTED[v["axis-color"]["part"][0]]
        for side, (_, _, got) in look["spines"].items():
            assert got == (color if side in part else "#000000"), side
    if "grid-lines" in v:
        assert tuple(vis for vis, _ in look["grid"]) == LINES[v["grid-lines"]["lines"][0]]
    if "grid-style" in v:
        g = v["grid-style"]
        if g["restyled"] == [True]:
            for visible, style in look["grid"]:
                assert not visible or style == [(DASH[g["line"][0]], g["density"][0], "#000000")]
            assert any(visible for visible, _ in look["grid"])
        else:
            assert not any(visible for visible, _ in look["grid"])
    if "font-family" in v:
        assert all(f == {v["font-family"]["family"][0]} for f in look["family"].values() if f)
    if "font-size" in v:
        sizes = v["font-size"]["size"]
        for groups, size in zip(SIZED, sizes):
            for g in groups:
                assert look["size"][g] <= {size}, g
    for key, prop, want, other in (("font-weight", "weight", 700, 400), ("italic", "style", "italic", "normal")):
        if key in v:
            chosen = v[key]["groups"][0]
            for group in ("axis labels", "tick numbers", "curve names"):
                if group in ("axis labels", "curve names", "tick numbers") and (key, group) != ("italic", "tick numbers"):
                    assert look[prop][group] <= {want if group in chosen else other}, (key, group)
            assert look[prop]["title"] <= {other}


@pytest.mark.parametrize("p", [1, 0.5])
def test_every_panel_draws_the_same_look_values_and_is_drawn_by_them(p):
    base = load().only(LOOK)
    for key in LOOK:
        base = base.set(key, p=p)
    with with_panels(base) as cfg:
        applied = {key: 0 for key in LOOK}
        for seed in range(10):
            s = make_plot(cfg, seed)
            assert len(s.panels) == 4
            for key in LOOK:
                runs = [panel.runs[key] for panel in s.panels]
                assert len({r.applied for r in runs}) == 1, (seed, key)  # applied in all panels or none
                assert all(r.values == runs[0].values for r in runs), (seed, key)  # the same draws
                applied[key] += runs[0].applied
            for panel in s.panels:
                check_panel(panel, {k: r.values for k, r in panel.runs.items() if k in LOOK and r.applied})
            if s.runs["proportions"].applied:
                w, h = s.spec.figsize
                assert w / h == pytest.approx(s.runs["proportions"].values["ratio"][0])
        if p == 0.5:
            assert sum(0 < n < 10 for n in applied.values()) >= 8, applied  # sometimes applied, sometimes not
        else:
            assert all(n == 10 for n in applied.values())
