"""Per-target training/test masks. Ground truth stays intact, including excluded targets."""
import numpy as np

from .visibility_raster import stroke, uniform

POINTS = ("left", "right", "peak", "tg")
TARGETS = POINTS + tuple(k + "_C" for k in POINTS) + ("dH", "event_y")


def available_targets(row):
    """Targets for numerical training or testing from a labels.rows or csv.DictReader row, without metadata."""
    out = {}
    for key in TARGETS:
        if row[key + "_state"] == "visible" and row[key + "_use"] in (True, "True", "1"):
            out[key] = (tuple(float(row[key + "_" + a]) for a in ("x", "y")) if key in POINTS
                        else float(row[key]))
    return out


def _mask(state, reason):
    return {"state": state, "reason": reason, "use": state == "visible"}


def _region(scene, data, low, high, *, contact=None, center=None):
    """Require evidence along the stroke, not any ink at the noiseless target coordinate."""
    if data is None:
        return _mask("review", "unverified_replay")
    if low is None or high is None:
        return _mask("review", "undefined_tangent")
    if contact is not None and any(a < contact < b for a, b in data.missing):
        return _mask("review", "missing_tangent_contact")
    gaps = [(a, b) for a, b in data.missing if a < high and b > low]
    if gaps:
        if center is None or any(a < center < b for a, b in gaps):
            return _mask("review", "incomplete_interval")
        # A gap near a flank may leave the summit intact. Test the connected part around it.
        low = max([low] + [b for a, b in gaps if b <= center])
        high = min([high] + [a for a, b in gaps if a >= center])
    selected = (low <= data.t) & (data.t <= high)
    columns = np.unique(data.columns[selected])
    seen = np.unique(data.columns[selected & data.hit])
    if not len(seen):
        if np.any((low <= data.changed_t) & (data.changed_t <= high)):
            return _mask("review", "off_stroke_difference")
        if not len(columns):
            return _mask("review", "no_projected_samples")
        # A coincident line or a second rendering of the same event can substitute for this stroke.
        if (sum(len(c.lines) for c in scene.curves) > 1
                or any(k in scene.runs and scene.runs[k].applied for k in ("zoom-panel", "zoom-fragment"))):
            return _mask("review", "possible_other_trace")
        return _mask("hidden", "no_local_contribution")
    if len(seen) == 1:
        return _mask("review", "single_column")
    if (high - low) * data.pixels_per_C < 1:
        return _mask("review", "unresolved_interval")
    if center is not None:
        support = data.t[selected & data.hit]
        if not (support.min() < center < support.max()):
            return _mask("review", "one_sided_stroke")
    if len(seen) < len(columns):
        return _mask("review", "partial_stroke")
    return _mask("visible", "stroke_present")


def _windows(line, ev, pts):
    """Each slope from the tangent intercept to its contact. Peak at half height, step over the transition."""
    start, end = [pts[k]["temperature_C"] if pts[k] else None for k in ("start", "end")]
    bounds = (None, None) if start is None or end is None else tuple(sorted((start, end)))
    t = line.fine
    profile = ev.profile(t)
    if ev.is_step:
        contact = t[np.argmax(np.abs(np.gradient(profile, t)))]
        cold = hot = contact
        center = bounds
    else:
        size = np.abs(profile)
        slope = np.gradient(size, t)
        peak = int(np.argmax(size))
        cold = t[np.argmax(slope[:peak + 1])]
        hot = t[peak + np.argmin(slope[peak:])]
        band = t[size >= ev.height / 2]
        center = (band[0], band[-1]) if len(band) else (t[peak], t[peak])
    first, last = (cold, hot) if line.direction == "heating" else (hot, cold)
    return {"start": (start, first), "end": (end, last),
            "peak": center, "tg": center, "dH": bounds}


def _point(scene, data, point, window, boundary):
    if not point["in_recording"]:
        return _mask("hidden", "outside_recording")
    if point["in_break"]:
        return _mask("hidden", "line_break")
    if point["xy_px"] is None:
        return _mask("review", "missing_position")
    if not point["inside_box"]:
        return _mask("hidden", "outside_axes")
    if not point["inside_image"]:
        return _mask("hidden", "outside_image")
    if boundary:
        evidence = _region(scene, data, *sorted(window), contact=window[1])
    else:
        evidence = _region(scene, data, *window, center=point["temperature_C"])
    if point["covered"] and evidence["use"]:
        return _mask("review", "cover_at_target")
    return evidence


def _physical(mask, issue, annotation=False):
    if annotation and not mask["use"]:
        return _mask("review", "possible_printed_value")
    if issue and mask["use"]:
        return _mask("review", issue)
    return mask.copy()


def _heat(scene, ev, masks, data, windows, issue):
    if ev.truth["dH"] is None:
        return _mask("na", "not_applicable")
    area = _region(scene, data, *windows["dH"])
    if area["use"] and not all(masks[k]["use"] for k in ("left", "right", "peak")):
        area = _mask("review", "incomplete_peak")
    if not issue:
        title = data.calibration[2].casefold()
        if scene.units.y_unit not in ("mW", "W/g", "mW/mg"):
            issue = "uncalibrated_heat_flow"
        elif "k/min" not in title:
            issue = "unverified_scan_rate"
        elif len({c.rate_K_per_min for c in scene.curves}) > 1:
            issue = "ambiguous_scan_rate"
        elif scene.units.per_mass and "mg" not in title:
            issue = "unverified_mass"
        elif scene.units.per_mass and len({c.mass_mg for c in scene.curves}) > 1:
            issue = "ambiguous_mass"
    return _physical(area, issue, "event-heat" in ev.info or "result-block" in ev.info or
                     ("name-results" in scene.runs and scene.runs["name-results"].applied))


def event_masks(scene, line, ev, reference):
    """Screen points, calibrated temperatures and other applicable numbers for one event of one branch."""
    pts = reference["points"]
    blank = uniform(scene.panels[0])
    data = None if blank else stroke(scene, line)
    x, y = data.calibration[:2] if data is not None else ("unverified_replay",) * 2
    windows = _windows(line, ev, pts)
    masks = {}
    for name in POINTS:
        key = reference["sides"].get(name) if name in ("left", "right") else name
        if key is not None and pts[key] is None:
            mask = _mask("na", "not_applicable")
        elif blank:
            mask = _mask("hidden", "uniform_image")
        elif key is None:
            mask = _mask("review", "undefined_tangent" if reference["order"] == "undefined_tangent"
                         else "ambiguous_order")
        else:
            mask = _point(scene, data, pts[key], windows[key], key in ("start", "end"))
        masks[name] = mask
        annotation = ("event-temperature" in ev.info or "result-block" in ev.info or
                      ("name-results" in scene.runs and scene.runs["name-results"].applied))
        masks[name + "_C"] = _physical(mask, x, annotation and not blank and mask["state"] != "na")
    top = masks["tg" if ev.is_step else "peak"]
    masks["event_y"] = _physical(top, y)
    masks["dH"] = (_mask("hidden", "uniform_image") if blank and ev.truth["dH"] is not None else
                   _heat(scene, ev, masks, data, windows, x or y))
    return masks


def image_route(figure, masks):
    """One route for an existing picture. A PlotFailed has no picture and never enters here."""
    if uniform(figure):
        return "refusal"
    if not masks:
        # A valid negative control still needs a visible recorded trace.
        for panel in figure.panels:
            for c in panel.curves:
                for line in c.lines:
                    data = stroke(panel, line)
                    if data is not None and len(np.unique(data.columns[data.hit])) > 1:
                        return "empty"
        return "review"
    if any(v["use"] for event in masks for v in event.values()):
        return "numeric"
    if any(v["state"] == "review" for event in masks for v in event.values()):
        return "review"
    return "refusal"
