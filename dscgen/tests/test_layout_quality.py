"""Final layout decisions apply to the entire figure, before the image stage."""
import json
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure
from matplotlib.transforms import IdentityTransform, blended_transform_factory

from dscgen import MUTATORS, PlotFailed, geometry_contacts, inspect_geometry, load, make_plot
from dscgen.layout_quality import check_layout
from dscgen.scene import Scene

from .helpers import with_test_mutators


def _draw_final(monkeypatch, fn, *keys):
    key = "axis-line-place"
    monkeypatch.setitem(MUTATORS, key, replace(MUTATORS[key], apply=lambda scene, run: scene.on("draw_final", fn)))
    return load().only([key, *keys])


def test_clean_figure_keeps_the_image_and_measures_only_once_per_distinct_dpi(monkeypatch):
    cfg = load().only(["event-number", "grid-lines", "rotation", "jpeg"]).set("event-number", count=2)
    measured, printed = [], []
    measure, savefig = geometry_contacts.measure, Figure.savefig

    def record_measure(scenes, fig, renderer):
        measured.append(fig.dpi)
        return measure(scenes, fig, renderer)

    def record_print(fig, *args, **kw):
        printed.append(kw["dpi"])
        return savefig(fig, *args, **kw)

    monkeypatch.setattr(geometry_contacts, "measure", record_measure)
    monkeypatch.setattr(Figure, "savefig", record_print)
    with plt.rc_context({"figure.dpi": 117}):
        ref = make_plot(cfg, 5)
        assert ref.layout_warnings is None and measured == []
        for strict in (False, True):
            scene = make_plot(cfg, 5, strict=strict)
            assert scene.layout_warnings == [] and scene.applied_keys == ref.applied_keys
            assert scene.png == ref.png and scene.output == ref.output
            np.testing.assert_array_equal(scene.points["xy"], ref.points["xy"])
    with plt.rc_context({"figure.dpi": 150}):
        report = inspect_geometry(cfg, 5, strict=True)
    assert report["status"] == "ok" and report["layout_warnings"] == []
    assert measured == [117, 150, 117, 150, 150] and printed == [150] * 3


def test_export_only_hits_on_second_panel_keep_the_same_geometry(monkeypatch):
    def place(scene, fig, axes):
        if scene.panel == 1:
            ax = axes["main"]
            ax.plot([.1, .9], [.35, .35], lw=3, transform=ax.transAxes)
            # Fix the glyphs in display rows so only the export renderer puts them on the stroke.
            y = ax.transAxes.transform((0, .35))[1] * scene.spec.dpi / fig.dpi
            for x in (.25, .75):
                ax.text(x, y, "H", va="center", transform=blended_transform_factory(ax.transAxes, IdentityTransform()))

    cfg = _draw_final(monkeypatch, place, "panels").set("panels", rows=1, cols=2)
    ref = make_plot(cfg, 5)
    scene = make_plot(cfg, 5, strict=False)
    assert scene.output == ref.output and len(scene.panels) == 2
    for panel, source in zip(scene.panels, ref.panels, strict=True):
        np.testing.assert_array_equal(panel.points["xy"], source.points["xy"])
    report = inspect_geometry(cfg, 5, strict=False)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["status"] == "warning" and report["plot_failure"] is None
    assert report["layout_warnings"] == scene.layout_warnings
    hit, = [w for w in scene.layout_warnings if w["code"] == "text-line"]
    assert hit["panel"] == 1 and hit["dpi"] == 150 and "'H'" in hit["reason"]
    layout, output = report["checks"]
    assert not any(c["rule"] == "text-line" for c in layout["contacts"])
    contacts = [c for c in output["contacts"] if c["rule"] == "text-line"]
    assert len(contacts) == 2 and all(c["severity"] == "info" for c in contacts)
    assert all(contacts[0][key] == hit[key] for key in ("a", "b", "point"))
    failed = inspect_geometry(cfg, 5, strict=True)
    assert failed["status"] == "error" and failed["plot_failure"] == report["reason"]
    assert failed["checks"] == report["checks"] and failed["layout_warnings"] == scene.layout_warnings
    with pytest.raises(PlotFailed) as err:
        make_plot(cfg, 5, strict=True)
    assert str(err.value) == failed["plot_failure"]


def test_text_collision_is_retained_once_without_relabelling_the_contacts(monkeypatch):
    def place(scene, fig, axes):
        for _ in range(2):
            axes["main"].text(.5, .5, "Tg", transform=axes["main"].transAxes)

    cfg = _draw_final(monkeypatch, place)
    legacy = inspect_geometry(cfg, 2)
    assert legacy["status"] == "error" and "layout_warnings" not in legacy
    warning = inspect_geometry(cfg, 2, strict=False)
    assert warning["status"] == "warning" and warning["reason"] == legacy["plot_failure"]
    assert warning["checks"] == legacy["checks"]
    # Both labels also meet the curve. That separate risk survives deduplication at both resolutions.
    collision, stroke = warning["layout_warnings"]
    assert collision == dict(panel=0, code="text-collision", rule="text-text", reason=legacy["plot_failure"])
    assert stroke["code"] == "text-curve"
    scene = make_plot(cfg, 2, strict=False)
    assert scene.output and scene.layout_warnings == warning["layout_warnings"]
    with pytest.raises(PlotFailed, match="text collision"):
        make_plot(cfg, 2, strict=True)


def test_legend_collision_keeps_other_contact_rules_on_the_same_panel(monkeypatch):
    def place(scene, fig, axes):
        if scene.panel == 0:
            ax = axes["main"]
            for label in ("AAA", "BBB"):
                ax.text(.5, .2, label, transform=ax.transAxes)
            ax.legend(["Legend"], loc="upper left")
            ax.text(.075, .935, "CCC", transform=ax.transAxes)

    cfg = _draw_final(monkeypatch, place, "panels").set("panels", rows=1, cols=2)
    report = inspect_geometry(cfg, 1, strict=False)
    assert report["status"] == "warning"
    assert [check["dpi"] for check in report["checks"]] == [100, 150]
    for check in report["checks"]:
        rules = [c["rule"] for c in check["contacts"]]
        assert "text-legend" in rules and rules.count("text-text") >= 2
    issues = [w for w in report["layout_warnings"] if w["panel"] == 0]
    assert issues[0]["code"] == "text-collision" and issues[0]["rule"] == "text-legend"
    assert [w["code"] for w in issues if w["code"] in ("text-legend", "text-text")] == ["text-text"]


def test_contact_policy_and_canvas_edge():
    def obj(kind):
        return dict(panel=0, axes="main", kind=kind, label="", curve=None, branch=None, event=None)

    check = dict(dpi=150, objects=[], contacts=[])

    def contact(a, b, severity):
        i = len(check["objects"])
        check["objects"].extend([obj(a), obj(b)])
        check["contacts"].append(dict(a=i, b=i + 1 if b != "edge" else None, rule=f"{a}-{b}",
                                      severity=severity, point=[1, 2]))

    kinds = ("text", "legend", "frame", "legend-sample", "tick", "spine", "fill", "curve", "line", "marker", "arrow")
    for kind in kinds:
        contact("text", kind, "info")
    contact("inset", "curve", "info")
    contact("legend", "curve", "info")
    contact("legend", "marker", "warning")
    scene = Scene(None, 0, strict=False)
    check_layout(scene, [check, {**check, "dpi": 200}])
    assert [w["code"] for w in scene.layout_warnings] == [*(f"text-{k}" for k in kinds), "legend-marker"]
    contact("text", "edge", "error")
    with pytest.raises(PlotFailed, match="text outside canvas"):
        check_layout(Scene(None, 0, strict=False), [check])


@pytest.mark.parametrize("strict", [False, True])
def test_unrelated_failures_keep_their_reasons(strict):
    with with_test_mutators() as cfg:
        cfg = cfg.only("test-fail")
        report = inspect_geometry(cfg, 7, strict=strict)
        assert report["status"] == "error" and report["plot_failure"] == "this plot cannot be made"
        assert report["checks"] == report["layout_warnings"] == []
        with pytest.raises(PlotFailed, match=report["plot_failure"]):
            make_plot(cfg, 7, strict=strict)


def test_partial_inspection_is_not_repeated_on_plot_failure(monkeypatch):
    calls = []
    measure = geometry_contacts.measure

    def fail(scenes, fig, renderer):
        calls.append(fig.dpi)
        if fig.dpi == 150:
            raise PlotFailed("failed during measurement")
        return measure(scenes, fig, renderer)

    monkeypatch.setattr(geometry_contacts, "measure", fail)
    report = inspect_geometry(load().only([]), 5, strict=False)
    assert calls == [100, 150] and [c["dpi"] for c in report["checks"]] == [100]
    assert report["status"] == "error" and report["plot_failure"] == "failed during measurement"
