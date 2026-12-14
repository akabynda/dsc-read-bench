"""Inspect one seed after the normal layout decisions and before PNG and image processing."""
from .labels import _plain
from .pipeline import _draw_execute, _prepare_figure, check_seed
from .scene import PlotFailed, Scene


def _panel(scene):
    """Keep actual calls separate from the probability draws, even on a partial run."""
    applied = scene.applied_keys
    pending = [key for key, r in scene.runs.items()
               if r.applied and key not in applied and r.mutator.stage != "image"]
    return _plain(dict(panel=scene.panel, attempt=scene.attempt, applied=applied, pending=pending,
                       skipped=[key for key, r in scene.runs.items() if not r.applied],
                       values={key: scene.runs[key].values for key in applied},
                       knobs=scene.knobs, rules=scene.rules.record()))


def _omitted_arrows(scene):
    """Only selected events have an arrow length. A recorded null means the target was cut off."""
    for curve in scene.curves:
        for line in curve.lines:
            for ev in line.drawn_events:
                if ev.info.get("event-arrow", {}).get("length") == [None]:
                    yield dict(panel=scene.panel, key="event-arrow", curve=curve.index, branch=line.branch,
                               event=ev.index, reason="the arrow target is outside the axes")


def _notices(scene):
    """Only explicit explanations recorded by mutators. An empty draw log need not mean no effect."""
    for key in scene.applied_keys:
        values = scene.runs[key].values
        fields = ("not_applied", "reason", "screen_spacing_overridden")
        reasons = [reason for name in fields for reason in values.get(name, ())]
        for name in ("overridden_limits", "overridden_strip_limits"):
            reasons.extend(item["reason"] for item in values.get(name, ()))
        if key in ("curve-spacing", "right-scale", "strips") and key in scene.info:
            reasons.append(scene.info[key])
        if key == "event-arrow":
            yield from _omitted_arrows(scene)
        if key == "grid-style" and values.get("restyled") == [False]:
            reasons.append("no visible grid lines to restyle")
        if key == "horizontal-line" and values.get("drawn") == [False]:
            reasons.append("zero lies outside the vertical limits" if values["level"] == ["zero"]
                           else "the selected curve was not drawn")
        if key == "inset" and values.get("arrow_drawn") == [False]:
            reasons.append("the inset covers the event, so the arrow was omitted")
        if key in ("inset", "zoom-panel", "zoom-fragment") and values.get("event") == [None] and not reasons:
            reasons.append("no event selected for this view")
        for reason in reasons:
            yield dict(panel=scene.panel, key=key, reason=reason)


def _positions(scenes):
    """Positions check_readability can move, in points, at the same layout dpi."""
    for s in scenes:
        for (name, corner), stack in s.texts._corner_stacks.items():
            if stack:
                yield (s.panel, "corner", name, corner), stack[0].xyann
        for name, ax in s.axes.items():
            key = ax.get_legend()
            if key is not None:
                yield (s.panel, "legend", name, None), key.get_bbox_to_anchor().p0 * (72 / ax.figure.dpi)
        for kind, labels in (("event", s.texts.artists("event texts")), ("name", s.texts.artists("curve names")),
                             ("rate", getattr(s.texts, "rate_labels", ()))):
            for a in labels:
                if getattr(a, "anncoords", None) == "offset points":
                    name = next((name for name, ax in s.axes.items() if a.axes is ax), None)
                    yield (s.panel, kind, name, a), a.xyann


class _Inspection:
    def __init__(self):
        self.before = {}
        self.adjustments = []
        self.checks = []

    def before_readability(self, scenes):
        self.before = dict(_positions(scenes))

    def measure(self, scenes, fig, dpi):
        from .geometry_contacts import measure

        if self.before:
            for key, (x, y) in _positions(scenes):
                u, v = self.before[key]
                if x != u or y != v:
                    panel, kind, axes, item = key
                    label = item.get_text() if kind in ("event", "name", "rate") else item
                    self.adjustments.append(dict(panel=panel, kind=kind, axes=axes, label=label,
                                                 shift_pt=[float(x - u), float(y - v)]))
            self.before.clear()
        layout = fig.dpi
        try:
            for density in dict.fromkeys((layout, dpi)):
                fig.set_dpi(density)
                renderer = fig.canvas.get_renderer()
                # Refresh ticks, legend samples, offsets and locators without printing or rasterizing the figure.
                with renderer._draw_disabled():
                    fig.draw(renderer)
                self.checks.append(measure(scenes, fig, renderer))
        finally:
            fig.set_dpi(layout)


def _describe(obj):
    kind, label = obj["kind"], obj["label"]
    parts = [f"panel {obj['panel']}", obj["axes"], kind]
    if obj["curve"] is not None:
        parts.append(str(obj["curve"]) if kind == "curve" else f"curve {obj['curve']}")
    if obj["branch"]:
        parts.append(f"branch {obj['branch']}")
    if obj["event"] is not None:
        parts.append(f"event {obj['event']}")
    if label and label not in parts:
        parts.append(repr(label))
    return " ".join(parts)


def _summary(failure, notices, checks):
    if failure is not None:
        return "error", failure
    for severity in ("error", "warning"):
        if severity == "warning" and notices:
            return severity, "panel {panel} {key}: {reason}".format(**notices[0])
        for check in checks:
            for contact in check["contacts"]:
                if contact["severity"] != severity:
                    continue
                objects = {o["id"]: o for o in check["objects"]}
                names = [_describe(objects[contact[k]]) for k in ("a", "b") if contact[k] is not None]
                x, y = contact["point"]
                return severity, f"{contact['rule']} at {check['dpi']:g} dpi ({x}, {y}) px: {' and '.join(names)}"
    return "ok", None


def inspect_geometry(cfg, seed):
    """Return a JSON-ready diagnosis for one seed without saving or running the image stage.

    Panels list actual apply calls, keys skipped by p and pending calls at failure. Selected image keys
    are deferred once per figure. Checks cover distinct layout and output resolutions on the same artists.
    Adjustments are accepted readability moves in points, positive right and up. A PlotFailed leaves
    its original reason and any available partial drawing. Other exceptions propagate as in make_plot.
    """
    check_seed(seed)
    scene = Scene(cfg, seed)
    inspection = _Inspection()
    panel_failures = []
    failure = None
    try:
        _prepare_figure(scene, panel_failures=panel_failures)
        scene.spec.inspection = inspection
        _draw_execute(scene)
    except PlotFailed as exc:
        failure = str(exc)
    notices = [notice for s in scene.panels for notice in _notices(s)]
    status, reason = _summary(failure, notices, inspection.checks)
    return dict(seed=seed, status=status, reason=reason, plot_failure=failure, requested=cfg.on_keys(),
                grid=list(scene.grid),
                panels=[_panel(s) for s in scene.panels], panel_failures=panel_failures, notices=notices,
                deferred=[k for k, r in scene.runs.items() if r.applied and r.mutator.stage == "image"],
                adjustments=inspection.adjustments, checks=inspection.checks)
