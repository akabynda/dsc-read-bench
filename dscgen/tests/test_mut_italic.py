"""Item 113, italic."""
import contextlib

import pytest
from matplotlib.mathtext import MathTextParser

from dscgen import MUTATORS, ConfigError, load, make_plot
from dscgen.mutator import Mutator
from dscgen.mutators.italic import symbolize
from dscgen.texts import GROUPS, text_in_corner

SAMPLE = "Tg = 50.1 °C, ΔH = 3.2 J/g, Tm Tc Cp (T), T1 Temperature Tgx"
ITALIC = list("Tg") + list("ΔH") + list("Tm") + list("Tc") + list("Cp") + ["T"]  # the symbols' glyphs, in order
OPTIONS = ("symbols", "axis labels", "curve names")


def is_italic(style):
    return "Italic" in style or "Oblique" in style


@contextlib.contextmanager
def probed(cfg):
    """cfg with a test mutator that puts SAMPLE in a corner text at draw_curves, a second one at draw_labels and an
    already-mathtext one, and notes, at draw_final after the others' hooks, each text's font style and, for mathtext,
    the font style of every glyph as matplotlib will draw it."""
    def early(scene, fig, axes):
        text_in_corner(scene, SAMPLE, "upper left")

    def late(scene, fig, axes):
        text_in_corner(scene, SAMPLE, "lower left")
        text_in_corner(scene, r"$\alpha$ Tg", "lower right", group="other")

    def read(scene, fig, axes):
        parser, info = MathTextParser("path"), {}
        for g in GROUPS:
            info[g] = []
            for a in scene.texts.artists(g):
                if not a.get_text():
                    continue
                glyphs = None
                if "$" in a.get_text():
                    parsed = parser.parse(a.get_text(), scene.spec.dpi, a.get_fontproperties())
                    glyphs = [(chr(g[2]), g[0].style_name) for g in parsed.glyphs]
                info[g].append((a.get_text(), a.get_fontstyle(), glyphs))
        scene.info["texts"] = info

    def apply(scene, m):
        scene.on("draw_curves", early)
        scene.on("draw_labels", late)
        scene.on("draw_final", read)
    probe = Mutator(9148, "probe-italic", "draw", {}, apply)
    MUTATORS[probe.key] = probe
    try:
        yield cfg.update({"mutators": {probe.key: {"on": True, "p": 1}}})
    finally:
        MUTATORS.pop(probe.key, None)


def cfg_with(groups, *others):
    return load().only(["italic", "y-name", *others]).set("italic", groups=groups).set("y-name", name=["dq/dt"])


def test_symbolize_marks_only_the_symbols():
    assert symbolize("Tg = 5 °C", False, False) == r"$\mathit{Tg}$ = 5 °C"
    assert symbolize("ΔH, Tm, Tc, Cp, T", False, False) == ", ".join(
        f"$\\mathit{{{s}}}$" for s in ("ΔH", "Tm", "Tc", "Cp", "T"))
    assert symbolize("Tg = 5", True, False) == r"$\mathbfit{Tg}$ = 5"
    for text in ("Temperature (°C)", "T1", "Tgx", "xT", "Heat flow", "Sample mass 5 mg", "DSC", "dq/dt (mW)"):
        assert symbolize(text, False, False) == text, text
    assert symbolize("dq/dt (mW), exo up", False, True) == r"d$\mathit{q}$/d$\mathit{t}$ (mW), exo up"
    assert symbolize("dT/dt", False, True) == r"d$\mathit{T}$/d$\mathit{t}$"  # one pass: no symbol inside a symbol
    assert symbolize("dq/dt", False, False) == "dq/dt"  # the rate form is an axis name only


def glyph_runs(glyphs):
    """The glyphs of a mathtext string as [characters, italic?] runs, spaces left out."""
    runs = []
    for char, style in glyphs:
        if char == " ":
            continue
        if runs and runs[-1][1] == is_italic(style):
            runs[-1][0] += char
        else:
            runs.append([char, is_italic(style)])
    return runs


def y_label_glyphs(s):
    (glyphs,) = [g for _, _, g in s.info["texts"]["axis labels"] if g]
    return glyphs


def test_only_the_symbols_are_italic_in_texts_and_in_axis_names():
    with probed(cfg_with(["symbols"])) as cfg:
        for seed in range(3):
            s = make_plot(cfg, seed)
            assert s.runs["italic"].values["groups"] == [["symbols"]]
            texts = s.info["texts"]
            assert len(texts["corner texts"]) == 2  # one added before draw_labels, one after it
            for text, style, glyphs in texts["corner texts"]:
                assert style == "normal"
                assert [ch for ch, st in glyphs if is_italic(st)] == ITALIC, text
            (alpha,) = texts["other"]
            assert alpha[0] == r"$\alpha$ Tg" and alpha[1] == "normal"  # mathtext already: left as it is
            labels = [t for t, _, g in texts["axis labels"] if not g]
            assert labels in (["Temperature (°C)"], ["Temperature (K)"])  # no symbol in it: not rewritten
            runs = glyph_runs(y_label_glyphs(s))
            assert runs[:4] == [["d", False], ["q", True], ["/d", False], ["t", True]]
            assert len(runs) == 5 and not runs[4][1]  # the unit and the exo note stay upright
            assert not any(g for _, _, g in texts["tick numbers"])  # tick numbers are never rewritten
            assert all(st == "normal" for g in GROUPS for _, st, _ in texts[g])
            assert s.title_text.startswith("Sample mass")


def test_the_symbols_are_italic_in_the_chosen_font_and_weight():
    cfg = load().only(["italic", "font-weight", "font-family", "y-name"]).set("italic", groups=["symbols"])
    cfg = cfg.set("font-weight", groups=["axis labels"]).set("font-family", family=["Times New Roman"])
    with probed(cfg.set("y-name", name=["dq/dt"])) as c:
        s = make_plot(c, 1)
        assert s.spec.rc["mathtext.fontset"] == "custom" and s.spec.rc["mathtext.it"] == "Times New Roman:italic"
        for _, _, glyphs in s.info["texts"]["corner texts"]:  # regular weight
            assert {st for ch, st in glyphs if is_italic(st)} == {"Italic"}
            assert {st for ch, st in glyphs if not is_italic(st)} == {"Regular"}
        y = y_label_glyphs(s)  # bold weight: bold italic symbols, bold the rest
        assert {st for ch, st in y if is_italic(st)} == {"Bold Italic"}
        assert {st for ch, st in y if not is_italic(st)} == {"Bold"}
    cfg = load().only(["italic", "font-weight", "y-name"]).set("italic", groups=["symbols"])  # DejaVu Sans
    with probed(cfg.set("font-weight", groups=["axis labels"]).set("y-name", name=["dq/dt"])) as c:
        s = make_plot(c, 1)
        assert "mathtext.fontset" not in s.spec.rc
        assert {st for ch, st in y_label_glyphs(s) if is_italic(st)} == {"Bold Oblique"}


def test_whole_axis_labels_or_curve_names():
    with probed(cfg_with(["axis labels"], "curve-count").set("curve-count", count=[3, 3])) as cfg:
        for seed in range(4):
            s = make_plot(cfg, seed)
            texts = s.info["texts"]
            assert [st for _, st, _ in texts["axis labels"]] == ["italic", "italic"]
            assert [g for _, _, g in texts["axis labels"]] == [None, None]  # no symbols rewritten
            assert all(st == "normal" for g in GROUPS if g != "axis labels" for _, st, _ in texts[g])
    with probed(cfg_with(["curve names"], "curve-count").set("curve-count", count=[3, 3])) as cfg:
        seen = False
        for seed in range(8):
            s = make_plot(cfg, seed)
            texts = s.info["texts"]
            if s.layout["legend"]:
                seen = True
                assert [st for _, st, _ in texts["curve names"]] == ["italic"] * 3
            assert all(st == "normal" for g in GROUPS if g != "curve names" for _, st, _ in texts[g])
        assert seen


def test_subsets_are_drawn_and_consistent():
    with probed(cfg_with(list(OPTIONS), "curve-count").set("curve-count", count=[3, 3])) as cfg:
        subsets = set()
        for seed in range(16):
            s = make_plot(cfg, seed)
            (groups,) = s.runs["italic"].values["groups"]
            subsets.add(tuple(groups))
            texts = s.info["texts"]
            assert all(st == "italic" for _, st, _ in texts["axis labels"]) == ("axis labels" in groups)
            if s.layout["legend"]:
                assert all(st == "italic" for _, st, _ in texts["curve names"]) == ("curve names" in groups)
            rewritten = all(g is not None for _, _, g in texts["corner texts"])
            assert rewritten == ("symbols" in groups)
        assert len(subsets) >= 4


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        cfg_with(["title"])
    with pytest.raises(ConfigError, match="non-empty list"):
        cfg_with([])


def test_a_text_the_font_cannot_draw_in_mathtext_is_left_as_it_is(caplog):
    """The hollow exo arrows are in no font but DejaVu Sans and the superscript minus in only some; mathtext has no
    fallback font, so such a label is not rewritten (its plain text falls back to DejaVu Sans) and no dummy glyph is
    drawn."""
    import logging

    def label(scene, m):
        scene.spec.ylabel.unit = "W g⁻¹"
        scene.spec.exo.form = "hollow arrow"
    base = load()
    extra = Mutator(9149, "probe-italic-label", "draw", {}, label)
    MUTATORS[extra.key] = extra
    try:
        for family in ("Arial", "Times New Roman", "Courier New", "DejaVu Sans"):
            cfg = base.only(["italic", "font-family", "y-name"]).set("italic", groups=["symbols"])
            cfg = cfg.set("font-family", family=[family]).set("y-name", name=["dq/dt"])
            with probed(cfg.update({"mutators": {extra.key: {"on": True, "p": 1}}})) as c:
                caplog.clear()
                with caplog.at_level(logging.DEBUG, logger="matplotlib"):
                    s = make_plot(c, 1)
                assert "dummy symbol" not in caplog.text and "does not have a glyph" not in caplog.text, (family, caplog.text)
                (text,) = [t for t, _, _ in s.info["texts"]["axis labels"] if "exo" in t]
                left = s.runs["italic"].values.get("left alone", [])
                if family == "DejaVu Sans":
                    assert left == [] and text.startswith("d$"), text  # the font has every glyph: rewritten
                else:
                    assert left == [text] and text.startswith("dq/dt"), (family, text)  # left as it was
    finally:
        MUTATORS.pop(extra.key, None)
