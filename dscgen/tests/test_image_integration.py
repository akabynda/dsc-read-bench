"""Image effects preserve whole text and use the appearance of the whole figure."""
import csv
import io

import numpy as np
import pytest
from matplotlib import font_manager
from PIL import Image, ImageFont

from dscgen import MUTATORS, PlotFailed, generate, load, make_plot
from dscgen.mutator import Mutator


def pixels(scene):
    return np.asarray(Image.open(io.BytesIO(scene.output)).convert("L"))


def test_caption_with_one_substance_preserves_the_selected_template():
    cfg = (load().only(["caption"]).update({"words": {"substances": ["PET"]}})
           .set("caption", template=["Fig. {n}. DSC curves of {substance} and {substance}."], lines=1))
    scene = make_plot(cfg, 0)
    values = scene.runs["caption"].values
    assert values["substances"] == [["PET", "PET"]]
    assert values["text"][0][0].endswith("DSC curves of PET and PET.")


def test_long_caption_on_narrow_plot_fits_without_changing_the_plot():
    base_cfg = load().only(["proportions"]).set("proportions", ratio=0.75)
    base = make_plot(base_cfg, 0)
    cfg = (base_cfg.set("caption", on=True, lines=1,
                        template=["Fig. {n}. DSC curves of {substance} and {substance}."])
           .update({"words": {"substances": ["carbamazepine", "griseofulvin"]}}))
    scene = make_plot(cfg, 0)
    w, h = base.image.size
    values = scene.runs["caption"].values
    size = values["font_size"][0]
    assert 8 <= size < round(0.03 * h)
    font = ImageFont.truetype(font_manager.findfont("DejaVu Serif"), size)
    assert round(0.02 * w) + font.getbbox(values["text"][0][0])[2] < w
    raster = pixels(scene)
    assert np.array_equal(raster[:h], pixels(base))
    assert (raster[h:, -10:] == 255).all()
    assert (raster[h:] < 128).sum() > 100
    np.testing.assert_array_equal(scene.image.xy, base.image.xy)


def test_unfit_caption_uses_plotfailed():
    cfg = (load().only(["caption"]).update({"words": {"substances": ["long" * 2000]}})
           .set("caption", lines=1))
    with pytest.raises(PlotFailed, match="caption.*fit"):
        make_plot(cfg, 0)


@pytest.mark.parametrize("cut", ["whole", "cut"])
def test_tall_side_column_keeps_all_forty_rows_and_the_original_plot(cut):
    base = make_plot(load(), 2)
    scene = make_plot(load().only(["page-text"]).set("page-text", sides=1, lines=40, cut=[cut]), 2)
    assert scene.runs["page-text"].values["edges"] == [["right"]]
    w, h = base.image.size
    raster = pixels(scene)
    assert scene.image.size[1] > h
    np.testing.assert_array_equal(raster[:h, :w], pixels(base))
    ink_rows = (raster[:, w:] < 128).any(axis=1)
    starts = np.flatnonzero(ink_rows & ~np.r_[False, ink_rows[:-1]])
    assert len(starts) == 40
    assert not ink_rows[-1]
    np.testing.assert_array_equal(scene.image.xy, base.image.xy)


def test_crop_rounding_to_zero_is_recorded_as_a_failed_plot(tmp_path):
    cfg = load().only(["page-margins"]).set("page-margins", margin=-0.4999)
    with pytest.raises(PlotFailed, match="no pixel"):
        make_plot(cfg, 0)
    with pytest.raises(PlotFailed):
        generate(cfg, 2, 0, tmp_path / "set")
    with (tmp_path / "set" / "failed.csv").open(encoding="utf-8", newline="") as handle:
        failures = list(csv.DictReader(handle))
    assert [row["seed"] for row in failures] == ["0", "1"]
    assert all("no pixel" in row["reason"] for row in failures)


def test_two_color_uses_the_lightest_curve_from_all_panels():
    cfg = (load().only(["panels", "curve-colors", "two-color"])
           .set("panels", rows=1, cols=2).set("two-color", share=0.2))
    scene = make_plot(cfg, 0)
    assert len(scene.panels) == 2
    assert scene.panels[0].curves[0].color == "#000000"
    assert scene.panels[1].curves[0].color == "#1f77b4"
    # Independently calculated from the second panel's RGB, on the white background.
    light = 0.299 * 31 + 0.587 * 119 + 0.114 * 180
    assert scene.runs["two-color"].values["threshold"] == pytest.approx([light + 0.2 * (255 - light)])
    assert len(scene.runs["two-color"].values["share"]) == 1


@pytest.mark.parametrize("color,alpha,gray", [("black", 0.2, 204), ("#cccccc", None, 204)])
def test_two_color_uses_rendered_alpha_and_opaque_pale_lines(monkeypatch, color, alpha, gray):
    def apply(scene, m):
        scene.spec.facecolor = "white"
        for curve in scene.curves:
            curve.line_kw.update(color=color, alpha=alpha, lw=4)

    probe = Mutator(number=9800, key="test-image-alpha", stage="layout", title="alpha probe", apply=apply, params={})
    cfg = load()
    monkeypatch.setitem(MUTATORS, probe.key, probe)
    cfg = cfg.update({"mutators": {probe.key: {"on": True, "p": 1}}})
    base = make_plot(cfg, 0)
    scene = make_plot(cfg.set("two-color", on=True, share=0.5), 0)
    assert scene.runs["two-color"].values["threshold"] == pytest.approx([gray + 0.5 * (255 - gray)])
    line_pixels = pixels(base) == gray
    assert line_pixels.sum() > 100
    assert (pixels(scene)[line_pixels] == 0).all()
    np.testing.assert_array_equal(scene.image.xy, base.image.xy)
