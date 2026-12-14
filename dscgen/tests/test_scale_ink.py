"""Only surviving numeric ticks, scale offsets and units establish calibration."""
import io
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from dscgen import MUTATORS, labels, load, make_plot, visibility_raster
from dscgen.generate import target_record


@pytest.mark.parametrize("seed,share,spots,turn,x,y", [
    # T/K loses K at this reduction. A spot over the erased label cannot supply the unit.
    (7, .51, 0, 0, "missing_unit", "missing_unit"),
    (7, .84, 0, 0, "", ""),
    (7, .45, 62, 0, "missing_unit", "missing_unit"),
    (7, .84, 62, 0, "", ""),
    # The 5 vanishes in 350 and 450, then only in 350. At .67 only the y decimal points vanish.
    (12, .40, 0, 0, "missing_tick_labels", "missing_tick_labels"),
    (12, .42, 0, 0, "", "missing_tick_labels"),
    (12, .67, 0, 0, "", "missing_tick_labels"),
    (12, .84, 0, 0, "", ""),
    (12, .40, 52, 0, "missing_tick_labels", "missing_tick_labels"),
    (12, .84, 52, 0, "", ""),
    (12, .42, 0, 3, "", "missing_tick_labels"),
    (12, .84, 0, 3, "", ""),
])
def test_calibration_after_scanning(seed, share, spots, turn, x, y):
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
    assert visibility_raster.stroke(scene, scene.curves[0]).calibration[:2] == (x, y)
    expected = {}
    for key in ("left", "right", "peak"):
        expected[key] = row[key + "_x"], row[key + "_y"]
        assert row[key + "_C"] is not None
        if not x:
            expected[key + "_C"] = row[key + "_C"]
        else:
            assert row[key + "_C_state"] == "review" and row[key + "_C_reason"] == x
    if not y:
        expected["event_y"] = row["event_y"]
    else:
        assert row["event_y_state"] == "review" and row["event_y_reason"] == y
    event, = labels.record(scene, path)["curves"][0]["events"]
    assert row["event_y"] == event["plot_points"]["peak"][1] is not None
    assert row["dH"] == event["truth"]["dH"] is not None
    assert row["dH_reason"] == (x or y or "unverified_scan_rate")
    target, = target_record(path, [row])["panels"][0]["curves"][0]["branches"][0]["events"]
    assert target == expected

    if seed == 12 and share == .42 and not turn:
        # Each minus still changes a single binary pixel. Only the decimal points vanish.
        ticks = scene.curves[0].handle.axes.yaxis.get_ticklabels()
        observed = {a.get_text(): scene._visibility_glyphs[a] for a in ticks if a in scene._visibility_glyphs}
        assert observed == {"−0.8": (2,), "−0.6": (2,), "−0.4": (2,)}

    if seed == 7 and (share == .45 or (share == .84 and not spots)):
        # Only the two negative labels are available in this check. At .45 the zero
        # next to each erased minus still produces contrast in the sign's ink box.
        axis = scene.curves[0].handle.axes.yaxis
        pair = [a for a in axis.get_ticklabels() if a.get_text() in ("−0.4", "−0.2")]
        assert len(pair) == 2

        def present(artist):
            return artist in pair or artist is axis.label

        issue = visibility_raster._scale(axis, scene.units.y_unit, present, axis.label,
                                         scene._visibility_glyphs.__getitem__)
        assert issue == ("missing_tick_labels" if share == .45 else "")


def test_inline_unit_survives_without_its_number():
    fig = Figure(figsize=(7, 4), dpi=150)
    canvas = FigureCanvasAgg(fig)
    ax = fig.subplots()
    line, = ax.plot([0, 1, 2], [0, 1, 0])
    ax.set_xticks([0, 1, 2], ["0", "1", "2 K"], fontfamily="DejaVu Sans Mono")
    ax.set_ylabel("Heat (mW)")
    canvas.draw()
    buf = io.BytesIO()
    canvas.print_png(buf)
    source = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    tick = ax.get_xticklabels()[-1]
    left, low, right, high = map(round, tick.get_window_extent().extents)
    mid = (left + right) // 2

    def issue(x0, x1, enabled=True):
        final = source.copy()
        final.paste("white", (x0, source.height - high, x1, source.height - low))
        scene = SimpleNamespace(geometry={"size": source.size}, spec=SimpleNamespace(dpi=fig.dpi),
                                png=buf.getvalue(), output=None, image=SimpleNamespace(format="png"),
                                runs={"unit-at-end": SimpleNamespace(applied=enabled, mutator=MUTATORS["unit-at-end"])},
                                units=SimpleNamespace(x_unit="K", y_unit="mW"))
        scene.panels = [scene]
        curve = SimpleNamespace(handle=line, axes_name="main")
        return visibility_raster._calibration(scene, curve, np.eye(3, 2), final)[:2]

    assert issue(left, mid) == ("", "")
    assert issue(mid, right) == ("missing_unit", "")
    assert issue(left, mid, enabled=False) == ("missing_unit", "")
    issue = visibility_raster._scale(ax.xaxis, "K", lambda a: a is not tick, ax.xaxis.label)
    assert issue == "missing_unit"


def test_only_distinct_printed_numbers_count():
    fig = Figure()
    canvas = FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.set_xticks([0, 1], ["−0,0", "0,0 K"])
    canvas.draw()
    issue = visibility_raster._scale(ax.xaxis, "K", lambda a: a.get_visible() and a.get_text(), ax.xaxis.label)
    assert issue == "missing_tick_labels"
    ax.set_xticks([0], ["1"])
    canvas.draw()
    tick, = ax.xaxis.get_major_ticks()
    tick.label2.set_visible(True)
    tick.label2.set_text("2 K")
    issue = visibility_raster._scale(ax.xaxis, "K", lambda a: a.get_visible() and a.get_text(), ax.xaxis.label)
    assert issue == "missing_tick_labels"
