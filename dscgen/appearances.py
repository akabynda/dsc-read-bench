"""Reference geometry for every rendering of a DSC event, including repetitions."""
from copy import copy

import numpy as np

from . import boundaries, stages

POLICY = "dsc-appearances-v1"
VIEWS = {"zoom": "zoom-panel", "inset": "inset", "zoom-fragment": "zoom-fragment"}


def provenance(panel, line, ev):
    """IDs are local to the figure. Repeated views share an ID, a calculated event has its own."""
    original = line.source or line
    key = f"{panel}/{original.index}/{original.branch}/{ev.index}"
    signal = "calculated" if line.calculated else "measured"
    return dict(signal=signal, view=VIEWS.get(line.axes_name, "original"), event_id=f"{signal}/{key}",
                derived_from=f"measured/{key}" if line.calculated else None)


def _shifted_event(source, factor, shift):
    """Item 29 rescales the whole original profile, including shape wrappers."""
    dx = shift * source.p["width_K"]
    ev = copy(source)
    ev.p = dict(source.p, event_C=source.center + dx, height=source.height * factor, noise_sd=0.)
    ev.profile = lambda t: factor * source.profile(t - dx)
    ev.extra = {}
    ev.info = {"calculated-curve": {"height_factor": factor, "shift_K": dx}}
    vars(ev).pop("top_marker", None)
    return ev


def _calculated(scene):
    if scene.calculated is None:
        return None
    spec, source, clean = scene.calculated
    data = scene.runs["calculated-curve"].values
    handle = next(h for s, h in zip(scene.spec.lines, scene.line_handles, strict=True) if s is spec)
    line = copy(source)
    line.source, line.calculated = source, True
    line.index, line.branches = len(scene.curves), []
    line.name = line.label = spec.kw["label"]
    line.handle, line.axes_name, line.color = handle, spec.axes, data["color"][0]
    line.noise, line.noise_sd, line.info, line.extra = "none", 0., {}, {}
    line.clean = line.noisy = clean
    line.noise_values = np.zeros_like(clean)
    line.y = line.y_clean = spec.y
    line.events = []
    for original, height, shift in zip(source.drawn_events, data.get("height", []), data.get("shift", []), strict=True):
        ev = _shifted_event(original, height, shift)
        # A shifted maximum outside the recorded range has no observed center.
        dev = ev.profile(line.fine)
        if ev.is_step:
            ordered = dev if line.direction == "heating" else dev[::-1] - dev[-1]
            if abs(ordered[0]) >= abs(ordered[-1]) / 2:
                continue
        elif np.argmax(np.abs(dev)) in (0, len(dev) - 1):
            continue
        ev.truth, ev.profile_area = stages._truth_and_area(ev, line.fine, line.rate_K_per_min, line.direction)
        strength = scene.runs.get("signal-strength")
        if not ev.is_step and strength is not None and strength.applied:
            ev.truth["dH"] *= strength.values["factor"][0]
        ev.plot_points = boundaries.plot_points(scene.units, line, ev, recording=True)
        line.events.append(ev)
    line.count = len(line.events)
    return line if line.events else None


def _inside(ev, ax):
    center = ev.plot_points.get("tg" if ev.is_step else "peak")
    if center is None:
        return False
    x, y = center
    return (min(ax.get_xlim()) <= x <= max(ax.get_xlim()) and min(ax.get_ylim()) <= y <= max(ax.get_ylim()))


def collect(scene):
    """Only copy centers in a rendered view. Keep out-of-bounds endpoints for masking."""
    groups = {}
    originals = [line for curve in scene.curves for line in curve.lines]
    calculated = _calculated(scene)
    if calculated is not None:
        originals.append(calculated)
        groups[calculated.axes_name, calculated.index] = calculated
    by_handle = {line.handle: line for line in originals if line.handle is not None}
    for name, before, handle in scene.copies:
        source = by_handle.get(before)
        if source is None or not handle.get_visible() or not handle.axes.get_visible():
            continue
        events = [copy(ev) for ev in source.drawn_events if _inside(ev, handle.axes)]
        if not events:
            continue
        for ev in events:
            # The view copies line artists only. Source annotations stay on the original event.
            vars(ev).pop("top_marker", None)
            ev.info = {k: v for k, v in ev.info.items() if k == "calculated-curve"}
            ev.extra = {k: v for k, v in ev.extra.items() if k.endswith("_in_break")}
        line = copy(source)
        line.source = source.source or source
        line.handle, line.axes_name = handle, name
        line.events, line.count, line.branches = events, len(events), []
        line.info = {k: v for k, v in (source.parent or source).info.items() if k == "line-breaks"}
        line.extra = {}
        # Item 101 plots line.y directly, without the masked LineSpec of item 22.
        if name == "zoom-fragment":
            line.parent = None
            line.info = {}
            for ev in events:
                ev.extra = {}
        key = name, source.index
        if key in groups:
            parent = groups[key]
            line.index, line.parent = parent.index, parent
            parent.branches.append(line)
        else:
            line.index = len(scene.curves) + len(groups)
            groups[key] = line
    return list(groups.values())
