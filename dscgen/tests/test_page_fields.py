"""A required field can survive styling and a crop that removes other lettering."""
import io
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from dscgen import MUTATORS, labels, load, make_plot, visibility, visibility_raster
from dscgen.image import ImageState
from dscgen.mutator import MutatorRun
from dscgen.numbers import NumberStyle, TickChain, TickFormatter


def base(*keys):
    return load().only(keys).set("base", event="melting", noise="low", baseline="flat", units="K_Wg", style="plain")


def rate(*keys, lines="two"):
    cfg = base("plot-title-visible", *keys)
    return cfg.set("plot-title-visible", template="{substance}, {rate} K/min", lines=lines)


def check(scene, reason=""):
    row, = labels.rows(scene, "plot.png", labels.columns(MUTATORS))
    assert row["peak_use"] and row["peak_C_use"]
    assert row["dH"] == scene.curves[0].drawn_events[0].truth["dH"] is not None
    assert row["event_y_use"] == (reason != "missing_unit")
    assert ("dH" in visibility.available_targets(row)) == (not reason)
    if reason:
        assert row["dH_state"] == "review" and row["dH_reason"] == reason


@pytest.mark.parametrize("seed", [76, 195])
def test_second_line_rate_survives_loss_of_name(seed):
    scene = make_plot(rate("page-margins"), seed)
    assert scene.image._source_box[1] == 39 and scene.title_text.endswith("\n10 K/min")
    check(scene)


@pytest.mark.parametrize("margin,top,reason", [
    ([-.117, .383], 50, ""),
    ([-.118, .382], 51, "unverified_scan_rate"),  # crops the dot of the i
    ([-.120, .380], 52, "unverified_scan_rate"),  # also clips both digits
    ([-.142, .358], 67, "unverified_scan_rate"),  # removes both digits
])
def test_crop_precedes_rotation_and_reduction(margin, top, reason):
    cfg = rate("page-margins", "rotation", "dpi").set("page-margins", margin=margin)
    cfg = cfg.set("rotation", angle=13).set("dpi", size="small", factor=1.75)
    scene = make_plot(cfg, 76)
    assert scene.image._source_box[1] == top
    check(scene, reason)


@pytest.mark.parametrize("key,seed,margin,right,reason", [
    ("mass-text", 105, [-.110, .390], 1007, ""),
    ("mass-text", 105, [-.111, .389], 1006, "unverified_mass"),
    ("rate-text", 7, [-.104, .396], 1008, ""),
    ("rate-text", 7, [-.105, .395], 1007, "unverified_scan_rate"),
])
def test_corner_field_crop_stops_at_ink_not_advance(key, seed, margin, right, reason):
    cfg = base("plot-title-visible", key, "page-margins").set("base", convention="exo_down")
    if key == "mass-text":
        cfg = cfg.set("base", units="C_mW").set("mass-text", form="{m} mg")
        cfg = cfg.set("plot-title-visible", template="{substance}, {rate} K/min", lines="one")
    else:
        cfg = cfg.set("rate-text", place="once in a corner", form="K/min")
        cfg = cfg.set("plot-title-visible", template="none", lines="one")
    scene = make_plot(cfg.set("page-margins", margin=margin), seed)
    assert scene.image._source_box[2] == right
    check(scene, reason)


@pytest.mark.parametrize("word,lines", [("Tm", "one"), ("Tm {123}", "two")])
def test_styling_a_symbol_in_the_name_preserves_the_field(word, lines):
    cfg = rate("italic", lines=lines).set("italic", groups=["symbols"])
    scene = make_plot(cfg.update({"words": {"substances": [word]}}), 6686)
    assert scene.curves[0].handle.axes.title.get_text().startswith(r"$\mathit{Tm}$")
    check(scene)


@pytest.mark.parametrize("styled", [False, True])
def test_unknown_markup_or_number_in_a_name_cannot_replace_the_rate(styled):
    word = "Tm 10 K/min"
    cfg = rate("italic").set("italic", groups=["symbols"]) if styled else rate()
    scene = make_plot(cfg.update({"words": {"substances": [word]}}), 6686)
    artist = scene.curves[0].handle.axes.title
    literal = artist.get_text()
    if styled:
        artist.set_text(literal.replace("\n10 K/min", "\n20 K/min"))
    else:
        artist.set_text(literal.replace("Tm", r"$\mathit{Tm}$"))
    scene.png = visibility_raster._render(scene, artist, hide=False)
    scene.output = visibility_raster._replay(scene, scene.png)
    check(scene, "unverified_scan_rate")


def test_lost_unit_in_styled_title_keeps_its_position():
    cfg = rate("italic", "page-margins").set("italic", groups=["symbols"])
    cfg = cfg.update({"words": {"substances": ["Tm 10 K/min"]}})
    scene = make_plot(cfg.set("page-margins", margin=[-.118, .382]), 76)
    check(scene, "unverified_scan_rate")


@pytest.mark.parametrize("name,margin,left,reason", [
    ("Power", [-.082, .418], 22, ""),  # only whitespace is cropped
    ("Power", [-.084, .416], 24, ""),  # the left edge of the P
    ("Normalized heat flow", [-.100, .400], 41, ""),
    ("Normalized heat flow", [-.122, .378], 64, ""),
    ("Normalized heat flow", [-.123, .377], 65, "missing_unit"),
    ("Normalized heat flow", [-.141, .359], 84, "missing_unit"),  # no W remains
])
def test_horizontal_y_unit_at_the_page_edge(name, margin, left, reason):
    keys = ["y-name", "y-title-turn", "exo-visible", "page-margins"]
    if left >= 64:
        keys.extend(["rotation", "dpi"])
    cfg = base(*keys).set("y-name", name=name).set("y-title-turn", turn="horizontal")
    cfg = cfg.set("exo-visible", place="nowhere").set("page-margins", margin=margin)
    if left >= 64:
        cfg = cfg.set("rotation", angle=13).set("dpi", size="small", factor=1.75)
    scene = make_plot(cfg, 61)
    assert scene.image._source_box[0] == left
    check(scene, reason)


@pytest.mark.parametrize("margin,top", [([-.1, .4], 31), ([-.134, .366], 54), (.08, None)])
def test_two_panels_share_the_crop_after_footer_and_border(margin, top):
    cfg = rate("panels", "footer", "outer-border", "page-margins").set("panels", rows=1, cols=2)
    cfg = cfg.set("footer", side="left", text="Proteus", lines=1)
    cfg = cfg.set("outer-border", width=1, margin=.01, color="black").set("page-margins", margin=margin)
    scene = make_plot(cfg, 76)
    assert scene.panels[1].image is scene.image
    if top is None:
        assert not hasattr(scene.image, "_source_box")
    else:
        # The top border adds 9 pixels before the page loses 40 or 63.
        assert scene.image._source_box == (0, top, 2100, 675)
    rows = labels.rows(scene, "plot.png", labels.columns(MUTATORS))
    assert len(rows) == 2 and all(r["dH_use"] == (top != 54) for r in rows)


def test_crop_without_panel_points():
    buf = io.BytesIO()
    Image.new("RGB", (20, 10), "white").save(buf, format="PNG")
    scene = SimpleNamespace(image=ImageState(buf.getvalue(), np.empty((0, 2))))
    settings = base("page-margins").set("page-margins", margin=-.1).mutators["page-margins"]
    mutator = MUTATORS["page-margins"]
    mutator.apply(scene, MutatorRun(mutator, settings, 76))
    assert scene.image.size == (16, 8) and not hasattr(scene.image, "_source_box")


def test_mathtext_tick_and_offset():
    fig = Figure(figsize=(7, 4), dpi=150)
    canvas = FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.set_xticks([1, 1.5, 2])
    ax.set_xlabel("T (K)")
    fmt = TickFormatter(TickChain(), NumberStyle(decimal_comma=True), precision=10)
    fmt.set_useMathText(True)
    fmt.set_useOffset(1.)
    fmt.set_scientific(False)
    ax.xaxis.set_major_formatter(fmt)
    canvas.draw()
    assert ax.get_xticklabels()[1].get_text() == r"$\mathdefault{0,5}$"
    offset = ax.xaxis.offsetText
    assert offset.get_text() == r"$\mathdefault{+1}$"

    def issue():
        canvas.draw()
        image = Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB")
        root = SimpleNamespace(geometry={"size": image.size}, image=SimpleNamespace(format="png"), runs={})
        args = root, np.eye(3, 2), image, canvas.get_renderer(), image
        return visibility_raster._scale(ax.xaxis, "K", lambda a: visibility_raster._text_present(a, *args),
                                        ax.xaxis.label, lambda a: visibility_raster._missing_glyphs(a, *args))

    assert issue() == ""
    offset.set_alpha(0)
    assert issue() == "missing_offset"
