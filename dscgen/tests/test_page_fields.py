"""Page margins, field formatting and heat values before and after cropping."""
import io
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from dscgen import MUTATORS, labels, load, make_plot
from dscgen.image import ImageState
from dscgen.mutator import MutatorRun
from dscgen.numbers import NumberStyle, TickChain, TickFormatter


def base(*keys):
    return load().only(keys).set("base", event="melting", noise="low", baseline="flat", units="K_Wg", style="plain")


def rate(*keys, lines="two"):
    cfg = base("plot-title-visible", *keys)
    return cfg.set("plot-title-visible", template="{substance}, {rate} K/min", lines=lines)


def check(scene):
    row, = labels.rows(scene, "plot.png", labels.columns(MUTATORS))
    event, = scene.curves[0].drawn_events
    assert row["peak_C"] == event.truth["peak_C"] is not None
    assert row["dH"] == event.truth["dH"] is not None
    assert row["event_y"] == event.plot_points["peak"][1]


def margins(scene):
    left, right, top, _ = scene.runs["page-margins"].values["margin"]
    w, h = scene.geometry["size"]
    return -round(left * w), -round(top * h), w + round(right * w)


@pytest.mark.parametrize("seed", [76, 195])
def test_second_line_rate_survives_loss_of_name(seed):
    scene = make_plot(rate("page-margins"), seed)
    assert margins(scene)[1] == 39 and scene.title_text.endswith("\n10 K/min")
    check(scene)


@pytest.mark.parametrize("margin,top", [([-.117, .383], 50), ([-.142, .358], 67)])
def test_crop_precedes_rotation_and_reduction(margin, top):
    cfg = rate("page-margins", "rotation", "dpi").set("page-margins", margin=margin)
    cfg = cfg.set("rotation", angle=13).set("dpi", size="small", factor=1.75)
    scene = make_plot(cfg, 76)
    assert margins(scene)[1] == top
    check(scene)


@pytest.mark.parametrize("key,seed,margin,right", [
    ("mass-text", 105, [-.111, .389], 1006),
    ("rate-text", 7, [-.105, .395], 1007),
])
def test_corner_field_crop_preserves_values(key, seed, margin, right):
    cfg = base("plot-title-visible", key, "page-margins").set("base", convention="exo_down")
    if key == "mass-text":
        cfg = cfg.set("base", units="C_mW").set("mass-text", form="{m} mg")
        cfg = cfg.set("plot-title-visible", template="{substance}, {rate} K/min", lines="one")
    else:
        cfg = cfg.set("rate-text", place="once in a corner", form="K/min")
        cfg = cfg.set("plot-title-visible", template="none", lines="one")
    scene = make_plot(cfg.set("page-margins", margin=margin), seed)
    assert margins(scene)[2] == right
    check(scene)


@pytest.mark.parametrize("word,lines", [("Tm", "one"), ("Tm {123}", "two")])
def test_styling_a_symbol_in_the_name_preserves_the_field(word, lines):
    cfg = rate("italic", lines=lines).set("italic", groups=["symbols"])
    scene = make_plot(cfg.update({"words": {"substances": [word]}}), 6686)
    assert scene.curves[0].handle.axes.title.get_text().startswith(r"$\mathit{Tm}$")
    check(scene)


@pytest.mark.parametrize("name,margin,left", [("Power", [-.082, .418], 22),
                                            ("Normalized heat flow", [-.141, .359], 84)])
def test_horizontal_y_unit_at_the_page_edge(name, margin, left):
    keys = ["y-name", "y-title-turn", "exo-visible", "page-margins"]
    if left >= 64:
        keys.extend(["rotation", "dpi"])
    cfg = base(*keys).set("y-name", name=name).set("y-title-turn", turn="horizontal")
    cfg = cfg.set("exo-visible", place="nowhere").set("page-margins", margin=margin)
    if left >= 64:
        cfg = cfg.set("rotation", angle=13).set("dpi", size="small", factor=1.75)
    scene = make_plot(cfg, 61)
    assert margins(scene)[0] == left
    check(scene)


@pytest.mark.parametrize("margin,top", [([-.1, .4], 31), ([-.134, .366], 54), (.08, None)])
def test_two_panels_share_the_crop_after_footer_and_border(margin, top):
    cfg = rate("panels", "footer", "outer-border", "page-margins").set("panels", rows=1, cols=2)
    cfg = cfg.set("footer", side="left", text="Proteus", lines=1)
    cfg = cfg.set("outer-border", width=1, margin=.01, color="black").set("page-margins", margin=margin)
    scene = make_plot(cfg, 76)
    assert scene.panels[1].image is scene.image
    # The border adds 9 pixels before the page loses 40 or 63.
    shift = scene.image.xy - np.concatenate([s.points["xy"] for s in scene.panels])
    if top is None:
        assert (shift[:, 1] > 0).all()
    else:
        np.testing.assert_allclose(shift[:, 1], -top, rtol=0, atol=1e-9)
    rows = labels.rows(scene, "plot.png", labels.columns(MUTATORS))
    assert len(rows) == 2
    for row, panel in zip(rows, scene.panels, strict=True):
        assert row["dH"] == panel.curves[0].drawn_events[0].truth["dH"] is not None


def test_crop_without_panel_points():
    buf = io.BytesIO()
    Image.new("RGB", (20, 10), "white").save(buf, format="PNG")
    scene = SimpleNamespace(image=ImageState(buf.getvalue(), np.empty((0, 2))))
    settings = base("page-margins").set("page-margins", margin=-.1).mutators["page-margins"]
    mutator = MUTATORS["page-margins"]
    mutator.apply(scene, MutatorRun(mutator, settings, 76))
    assert scene.image.size == (16, 8) and scene.image.xy.shape == (0, 2)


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
