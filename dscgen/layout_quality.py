"""Handle unresolved layout issues for the whole drawing."""
from .scene import PlotFailed


def layout_issue(scene, code, reason, *, rule=None):
    """Keep warnings on the first panel. Without a collector the fit is strict."""
    first = getattr(scene, "panels", (scene,))[0]
    issues = getattr(first, "layout_warnings", None)
    if issues is None:
        raise PlotFailed(reason)
    issue = dict(code=code, panel=scene.panel, reason=reason)
    if rule is not None:
        issue["rule"] = rule
    issues.append(issue)


def measure_layout(scenes, fig, dpi):
    """Measure once at each distinct resolution, without encoding the figure."""
    from .geometry_contacts import measure

    layout = fig.dpi
    try:
        for density in dict.fromkeys((layout, dpi)):
            fig.set_dpi(density)
            renderer = fig.canvas.get_renderer()
            # Refresh ticks, legend samples, offsets and locators without printing or rasterizing the figure.
            with renderer._draw_disabled():
                fig.draw(renderer)
            yield measure(scenes, fig, renderer)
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


def contact_reason(check, contact):
    """Use the same witness in the geometry report and the figure's warning."""
    names = [_describe(check["objects"][contact[k]]) for k in ("a", "b") if contact[k] is not None]
    x, y = contact["point"]
    return f"{contact['rule']} at {check['dpi']:g} dpi ({x}, {y}) px: {' and '.join(names)}"


def check_layout(scene, checks):
    """Keep the first witness per panel and rule. Detailed contacts stay in the inspection report."""
    issues = scene.layout_warnings
    seen = {(w["panel"], w["rule"]) for w in issues if w["code"] == "text-collision" and "rule" in w}
    for check in checks:
        for contact in check["contacts"]:
            rule = contact["rule"]
            if rule == "text-edge":
                raise PlotFailed(f"text outside canvas: {contact_reason(check, contact)}")
            # The automatic legend's field is movable. Other fields and inset covers are informational.
            if not rule.startswith("text-") and contact["severity"] != "warning":
                continue
            a, b = contact["a"], contact["b"]
            panel = check["objects"][a]["panel"]
            if (panel, rule) in seen:
                continue
            seen.add((panel, rule))
            issues.append(dict(panel=panel, code=rule, reason=contact_reason(check, contact), dpi=check["dpi"],
                               point=contact["point"], a=a, b=b))
    if scene.strict_layout and issues:
        raise PlotFailed(issues[0]["reason"])
