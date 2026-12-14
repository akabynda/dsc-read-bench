"""Axis units, tick calibration and event values under image-stage transformations."""
import pytest

from dscgen import MUTATORS, labels, load, make_plot


@pytest.mark.parametrize("seed,share,spots,turn", [(7, .45, 62, 0), (12, .40, 0, 0), (12, .42, 0, 3)])
def test_calibration_after_scanning(seed, share, spots, turn):
    changes = {"font-size": {}, "font-family": dict(family="Times New Roman"),
               "plot-title-visible": dict(template="none"), "curve-colors": dict(palette="one black"),
               "curve-thickness": dict(width=3), "two-color": dict(share=share),
               "dpi": dict(factor=3 if seed == 7 else 1.5, size="small")}
    if seed == 7:
        changes.update({"x-name": dict(name="T"), "unit-separator": dict(sign="slash")})
    else:
        changes["tick-step"] = dict(ticks=[2, 4])
        if not spots:
            changes["jpeg"] = dict(quality=80)
    if turn:
        changes["rotation"] = dict(angle=turn)
    if spots:
        changes["specks"] = dict(count=spots, size=3)
    cfg = load().only(changes).set("base", event="melting", noise="low", baseline="flat", units="K_Wg", style="plain")
    for key, params in changes.items():
        cfg = cfg.set(key, **params)
    scene = make_plot(cfg, seed)
    path = "test" + scene.image.ext
    row, = labels.rows(scene, path, labels.columns(MUTATORS))
    event, = labels.record(scene, path)["curves"][0]["events"]
    assert row["event_y"] == event["plot_points"]["peak"][1] is not None
    assert row["dH"] == event["truth"]["dH"] is not None
    assert (row["x_unit"], row["y_unit"]) == ("K", "W/g")
    for key in ("x_step", "y_step"):
        assert row[key] == scene.geometry[key] is not None
    for key in ("left", "right", "peak"):
        assert row[key + "_C"] is not None and row[key + "_x"] is not None and row[key + "_y"] is not None


@pytest.mark.parametrize("key", ["strips", "right-scale"])
def test_shared_temperature_axis_and_y_unit(key):
    cfg = load().only(["curve-count", key]).set("curve-count", count=2)
    scene = make_plot(cfg, 6686)
    items = labels.rows(scene, "test.png", labels.columns(MUTATORS))
    assert len(items) == 2
    for row, line in zip(items, scene.curves, strict=True):
        event, = line.drawn_events
        assert row["peak_C"] == event.truth["peak_C"] is not None
        assert row["event_y"] == event.plot_points["peak"][1]
