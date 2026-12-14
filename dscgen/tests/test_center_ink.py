"""Centers of narrow peaks and steps after image-stage changes."""
import io

import pytest
from PIL import Image

from dscgen import MUTATORS, labels, load, make_plot


def narrow(event="melting"):
    options = {"peak-width": dict(width=.008), "x-margin": dict(margin=.25),
               "y-margin": dict(margin=3.5), "proportions": dict(ratio=.75),
               "specks": dict(count=12, size=102)}
    cfg = load().only(options).set("base", event=event, noise="low", baseline="flat",
                                   style="plain", convention="exo_down", units="C_mW")
    for key, values in options.items():
        cfg = cfg.set(key, **values)
    return cfg


def narrow_step():
    cfg = narrow("glass_transition").set("step-width", on=True, width=.008)
    cfg = cfg.set("curve-thickness", on=True, width=3).set("noise-level", on=True, sigma=0)
    return cfg.set("rotation", on=True, angle=.11).set("specks", count=115, size=21)


@pytest.mark.parametrize("kind", ["peak", "tg"])
@pytest.mark.parametrize("jpeg", [False, True])
def test_specks_and_compression_preserve_event_values(kind, jpeg):
    cfg = narrow_step() if kind == "tg" else narrow()
    scene = make_plot(cfg.set("jpeg", on=jpeg, quality=65), 105)
    original = make_plot(cfg.set("specks", on=False), 105)
    assert scene.png == original.png and scene.output != original.output
    path = "plot" + scene.image.ext
    row, = labels.rows(scene, path, labels.columns(MUTATORS))
    base, = labels.rows(original, path, labels.columns(MUTATORS))
    event, = labels.record(scene, path)["curves"][0]["events"]
    assert row[kind + "_C"] == event["truth"][kind + "_C"] is not None
    assert row["event_y"] == event["reference"]["points"][kind]["plot_xy"][1]
    assert not row[kind + "_covered"] and not row[kind + "_in_break"]
    for field in ("peak_C", "tg_C", "event_y", "dH", "start_C", "end_C", kind + "_x", kind + "_y"):
        assert row[field] == base[field]


def test_noisy_peak_keeps_clean_coordinates():
    scene = make_plot(load().only(["noise-level"]).set("noise-level", sigma=.1), 174)
    row, = labels.rows(scene, "test.png", labels.columns(MUTATORS))
    pixel = Image.open(io.BytesIO(scene.output)).convert("RGB").getpixel((int(row["peak_x"]), int(row["peak_y"])))
    assert pixel == (255, 255, 255)
    assert row["peak_C"] == scene.curves[0].drawn_events[0].truth["peak_C"] is not None
