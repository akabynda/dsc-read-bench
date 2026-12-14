"""Peak values and geometry after rotation, cropping and specks."""
import numpy as np
import pytest

from dscgen import MUTATORS, labels, load, make_plot


@pytest.mark.parametrize("cut_mass", [False, True])
def test_rotated_summit_independent_of_mass(cut_mass):
    options = {"page-margins": dict(margin=(-.11, .39)), "rotation": dict(angle=13)}
    if cut_mass:
        options["plot-title-visible"] = dict(template="{substance}, {rate} K/min", lines="one")
        options["mass-text"] = dict(form="{m} mg")
    cfg = load().only(options).set("base", event="melting", noise="low", baseline="flat",
                                   style="plain", convention="exo_down", units="C_mW")
    for key, values in options.items():
        cfg = cfg.set(key, **values)
    scene = make_plot(cfg, 105)
    row, = labels.rows(scene, "plot.png", labels.columns(MUTATORS))
    event, = labels.record(scene, "plot.png")["curves"][0]["events"]
    assert event["reference"]["points"]["peak"]["xy_px"] == [row["peak_x"], row["peak_y"]]
    assert row["peak_C"] == event["truth"]["peak_C"] == pytest.approx(213.17)
    assert event["plot_points"]["peak"][1] == row["event_y"]
    assert row["dH"] == event["truth"]["dH"] is not None


@pytest.mark.parametrize("spots", [False, True])
def test_thick_curve_with_and_without_specks(spots):
    options = {"peak-width": dict(width=.008), "noise-level": dict(sigma=0),
               "x-margin": dict(margin=.25), "y-margin": dict(margin=3.5),
               "curve-thickness": dict(width=3), "proportions": dict(ratio=.75),
               "rotation": dict(angle=.12), "specks": dict(on=spots, count=12, size=102)}
    cfg = load().only(options).set("base", event="melting", noise="low", baseline="flat",
                                   style="plain", convention="exo_down", units="C_mW")
    for key, values in options.items():
        cfg = cfg.set(key, **values)
    scene = make_plot(cfg, 105)
    row, = labels.rows(scene, "plot.png", labels.columns(MUTATORS))
    assert not row["peak_covered"] and not row["peak_in_break"]
    assert row["peak_inside_image"] and row["peak_C"] == pytest.approx(182.77)


def test_clipped_contact_with_intercept_still_in_frame():
    cfg = load().only(["cut-tip"]).set("base", event="melting", noise="low", convention="exo_up")
    scene = make_plot(cfg.set("cut-tip", share=.52, side="bottom"), 14)
    row, = labels.rows(scene, "plot.png", labels.columns(MUTATORS))
    line, = scene.curves
    assert np.interp(264.84, line.T, line.y) < min(line.handle.axes.get_ylim())
    assert row["right_inside_box"] and not row["peak_inside_box"]
    assert row["dH"] == line.drawn_events[0].truth["dH"] is not None
