"""The ordinary chain up to the laid-out figure, including failures and probability draws."""
import json
from dataclasses import replace

import matplotlib.pyplot as plt
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from dscgen import MUTATORS, PlotFailed, geometry_contacts, inspect_geometry, load, make_plot
from dscgen.geometry_summary import summarize
from dscgen.image import ImageState
from dscgen.texts import text_in_corner

from .helpers import with_test_mutators


def test_geometry_never_prints_or_enters_the_image_stage(monkeypatch):
    cfg = load().only(["event-number", "jpeg", "rotation", "dpi"]).set("event-number", count=2).set("dpi", p=0)
    original = cfg.to_dict()
    figures = plt.get_fignums()

    def forbidden(*args, **kw):
        pytest.fail("PNG or image processing during geometry inspection")

    monkeypatch.setattr(Figure, "savefig", forbidden)
    monkeypatch.setattr(FigureCanvasAgg, "print_png", forbidden)
    monkeypatch.setattr(ImageState, "__init__", forbidden)
    monkeypatch.setattr(ImageState, "encode", forbidden)
    with plt.rc_context({"figure.dpi": 117}):
        report = inspect_geometry(cfg, 5)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert cfg.to_dict() == original and plt.get_fignums() == figures
    assert report["seed"] == 5 and report["status"] == "ok" and report["reason"] is None
    assert report["requested"] == cfg.on_keys() and report["deferred"] == ["rotation", "jpeg"]
    panel, = report["panels"]
    assert panel["applied"] == ["event-number"] and panel["values"]["event-number"]["count"] == [2]
    assert panel["skipped"] == ["dpi"] and panel["pending"] == []
    assert [c["dpi"] for c in report["checks"]] == [117, 150]
    assert all(c["objects"] for c in report["checks"])


def test_panel_attempts_and_draws_match_make_plot():
    with with_test_mutators() as cfg:
        cfg = (cfg.only(["test-panels", "test-panel-fails", "test-float", "test-shared-size", "jpeg"])
               .set("test-panels", rows=1, cols=2).set("test-float", p=.5))
        reference = make_plot(cfg, 5)
        report = inspect_geometry(cfg, 5)
        assert report["grid"] == [1, 2] and report["deferred"] == ["jpeg"]
        assert report["notices"] == []
        assert report["panel_failures"] == [dict(panel=1, attempt=i, reason=f"panel 1 on try {i}") for i in range(2)]
        for panel, s in zip(report["panels"], reference.panels, strict=True):
            assert (panel["panel"], panel["attempt"]) == (s.panel, s.attempt)
            assert panel["applied"] == [k for k in s.applied_keys if k != "jpeg"]
            assert panel["skipped"] == [k for k, r in s.runs.items() if not r.applied]
            assert panel["values"] == {k: s.runs[k].values for k in panel["applied"]}
        assert report["checks"][-1]["size"] == list(reference.image.size)
        assert {o["panel"] for o in report["checks"][-1]["objects"]} == {0, 1}
        assert reference.output == make_plot(cfg, 5).output


def test_early_failure_retains_the_original_seed_and_pending_calls():
    with with_test_mutators() as cfg:
        cfg = cfg.only(["test-fail", "test-float", "jpeg"])
        report = inspect_geometry(cfg, 7)
    assert report["seed"] == 7 and report["status"] == "error"
    assert report["reason"] == report["plot_failure"] == "this plot cannot be made"
    assert report["checks"] == [] and report["deferred"] == ["jpeg"]
    panel, = report["panels"]
    assert panel["applied"] == ["test-fail"] and panel["pending"] == ["test-float"]
    assert not panel["skipped"]


def test_recorded_non_application_in_every_panel_and_one_density():
    cfg = load().only(["panels", "zoom-panel"]).set("panels", rows=1, cols=2)
    with plt.rc_context({"figure.dpi": 150}):
        report = inspect_geometry(cfg, 3)
    assert len(report["checks"]) == 1
    assert report["status"] == "warning" and "zoom-panel" in report["reason"]
    assert report["plot_failure"] is None
    assert report["notices"] == [dict(key="zoom-panel", panel=i, reason="a panel of a figure") for i in range(2)]
    assert all(p["applied"] == ["panels", "zoom-panel"] for p in report["panels"])


@pytest.mark.parametrize("scales, seed, reason", [
    ("one scale", 0, "strips stack centres at fixed intervals"),
    ("own scales", 1, "each strip has its own vertical limits"),
])
def test_strips_report_the_recorded_curve_spacing_override(scales, seed, reason):
    cfg = (load().only(["curve-spacing", "curve-count", "strips"])
           .set("curve-count", count=2).set("strips", scales=scales))
    report = inspect_geometry(cfg, seed)
    assert report["panels"][0]["values"]["curve-spacing"]["screen_spacing_overridden"] == [reason]
    assert report["notices"] == [dict(panel=0, key="curve-spacing", reason=reason)]
    assert report["status"] == "warning" and report["plot_failure"] is None
    assert reason in report["reason"]
    summary = summarize([report])
    assert summary["counts"]["warning"] == 1
    assert summary["notices"] == [dict(key="curve-spacing", reason=reason, scenes=1, example_seed=seed)]


@pytest.mark.parametrize("side, branch", [("bottom", 0), ("top", 1)])
def test_omitted_event_arrow_has_its_owner(side, branch):
    cfg = (load().only(["event-arrow", "return-loop", "cut-tip"])
           .set("base", style="plain", noise="low", event="melting", convention="exo_up")
           .set("event-arrow", events="all", length=.1).set("cut-tip", share=.6, side=side))
    lines = make_plot(cfg, 300).curves[0].lines
    assert lines[branch].drawn_events[0].info["event-arrow"]["length"] == [None]
    assert lines[1 - branch].drawn_events[0].info["event-arrow"]["length"][0] > 0
    report = inspect_geometry(cfg, 300)
    notice, = report["notices"]
    assert notice == dict(panel=0, key="event-arrow", curve=0, branch=branch, event=0,
                          reason="the arrow target is outside the axes")
    assert report["status"] == "warning" and report["plot_failure"] is None


def test_no_grid_to_restyle():
    cfg = load().only(["grid-lines", "grid-style"]).set("grid-lines", lines="none")
    report = inspect_geometry(cfg, 0)
    assert report["status"] == "warning"
    assert report["notices"] == [dict(panel=0, key="grid-style", reason="no visible grid lines to restyle")]
    assert inspect_geometry(cfg.set("grid-lines", lines="both"), 0)["notices"] == []


def test_missing_views_lines_and_scales_have_explicit_reasons():
    views = ["inset", "zoom-panel", "zoom-fragment"]
    keys = [*views, "event-number", "right-scale", "axis-line-place", "horizontal-line", "y-offset"]
    cfg = (load().only(keys).set("event-number", count=[0, 1]).set("horizontal-line", level="zero")
           .set("axis-line-place", place="through zero").set("y-offset", offset=10))
    report = inspect_geometry(cfg, 1)
    assert report["status"] == "warning" and report["plot_failure"] is None
    panel, = report["panels"]
    assert panel["values"]["event-number"]["count"] == [0] and set(panel["applied"]) == set(keys)
    reasons = {n["key"]: n["reason"] for n in report["notices"]}
    assert len(report["notices"]) == len(reasons) == 6
    assert all("no event" in reasons[k] for k in views)
    assert "two curves" in reasons["right-scale"]
    assert "zero" in reasons["horizontal-line"] and "zero" in reasons["axis-line-place"]


def test_unresolved_contact_has_the_same_failure_and_both_measurements(monkeypatch):
    def collide(scene, run):
        def place(scene, fig, axes):
            for _ in range(2):
                axes["main"].text(.5, .5, "Tg", transform=axes["main"].transAxes)
        scene.on("draw_final", place)

    key = "axis-line-place"
    cfg = load().only(key)
    monkeypatch.setitem(MUTATORS, key, replace(MUTATORS[key], apply=collide))
    figures = plt.get_fignums()
    with pytest.raises(PlotFailed, match="text collision") as error:
        make_plot(cfg, 2)
    report = inspect_geometry(cfg, 2)
    assert plt.get_fignums() == figures
    assert report["status"] == "error" and report["reason"] == str(error.value)
    assert len(report["checks"]) == 2 and not report["adjustments"]
    for check in report["checks"]:
        assert any(c["rule"] == "text-text" and c["severity"] == "error" for c in check["contacts"])


def test_accepted_corner_slide_is_separate_from_final_contacts(monkeypatch):
    def obstruct(scene, run):
        def place(scene, fig, axes):
            text_in_corner(scene, "mass", "upper left")
            ax = axes["main"]
            ax.text(.02, .98, "mass", va="top", transform=ax.transAxes)
        scene.on("draw_labels", place)

    key = "axis-line-place"
    monkeypatch.setitem(MUTATORS, key, replace(MUTATORS[key], apply=obstruct))
    report = inspect_geometry(load().only(key), 2)
    assert report["status"] == "ok" and all(c["counts"]["error"] == 0 for c in report["checks"])
    move, = report["adjustments"]
    assert move["kind"] == "corner" and move["label"] == "upper left" and any(move["shift_pt"])


def test_unexpected_errors_propagate_and_figures_are_closed(monkeypatch):
    figures = plt.get_fignums()
    with with_test_mutators() as cfg:
        with pytest.raises(ValueError, match="seed"):
            inspect_geometry(cfg, -1)
        with pytest.raises(ZeroDivisionError, match="bug"):
            inspect_geometry(cfg.only("test-bug"), 6)
        with pytest.raises(RuntimeError, match="drawing failed"):
            inspect_geometry(cfg.only(["test-panels", "test-draw-error"]), 1)

    seen = []
    measure = geometry_contacts.measure

    def fail_at_export(scenes, fig, renderer):
        if fig.dpi == 150:
            seen.append(fig)
            raise RuntimeError("geometry measurement")
        return measure(scenes, fig, renderer)

    monkeypatch.setattr(geometry_contacts, "measure", fail_at_export)
    with plt.rc_context({"figure.dpi": 117}), pytest.raises(RuntimeError, match="geometry measurement"):
        inspect_geometry(load().only([]), 5)
    fig, = seen
    assert fig.dpi == 117 and plt.get_fignums() == figures
