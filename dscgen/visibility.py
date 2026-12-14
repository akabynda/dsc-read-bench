"""Per-target training/test masks. Ground truth stays intact, including excluded targets."""
from string import Formatter

import numpy as np

from .visibility_raster import center_erased, printed, stroke, uniform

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


def _missing_at(gaps, t):
    """Gaps are open. A singleton marks an excluded point on a crop edge."""
    return any(a < t < b or a == t == b for a, b in gaps)


def _connected_edges(scene, data, low, high, center, selected, columns, seen):
    """Prove that a continuous stroke crosses a partially sampled edge column."""
    from scipy.ndimage import label

    if not getattr(data, "centers", None) or center not in data.centers:
        return False
    if columns[-1] - columns[0] + 1 != len(columns):
        return False
    missing = np.setdiff1d(columns, seen, assume_unique=True)
    if np.isin(missing, columns[1:-1]).any():
        return False

    # Only the final pixel centre may fall outside the window. Every source
    # sample in the crossing must belong to this window on this branch.
    use = data.hit & (selected | np.isin(data.columns, missing))
    use &= (low <= data.source_t[0]) & (data.source_t[1] <= high)
    for a, b in data.missing:
        if b <= low:
            use &= data.t > b
        if a >= high:
            use &= data.t < a
    if not use.any():
        return False

    # A single side-connected component must supply every column and both
    # sides of the centre within the original, unexpanded temperature window.
    y, x = np.divmod(data.path[use], scene.image.size[0])
    y, x = y - y.min(), x - x.min()
    mask = np.zeros((y.max() + 1, x.max() + 1), bool)
    mask[y, x] = True
    groups = label(mask)[0][y, x]
    inside, t, cols = selected[use], data.t[use], data.columns[use]
    left = inside & (t < center) & (data.source_t[0, use] < center)
    right = inside & (t > center) & (data.source_t[1, use] > center)
    # Thick flanks can touch below an erased summit. Require ink at the
    # measured noisy centre on that very component, before and after projection.
    middle = inside & np.isin(np.flatnonzero(use), data.centers[center])
    for g in np.unique(groups[middle]):
        same = groups == g
        if (same & left).any() and (same & right).any() and len(np.unique(cols[same])) == len(columns):
            return True
    return False


def _region(scene, data, low, high, *, contact=None, center=None):
    """Require evidence along the stroke, not any ink at the noiseless target coordinate."""
    if data is None:
        return _mask("review", "unverified_replay")
    if low is None or high is None:
        return _mask("review", "undefined_tangent")
    if contact is not None and _missing_at(data.missing, contact):
        return _mask("review", "missing_tangent_contact")
    gaps = [(a, b) for a, b in data.missing if a < high and b > low]
    if gaps:
        if center is None or _missing_at(gaps, center):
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
        if center is None or not _connected_edges(scene, data, low, high, center, selected, columns, seen):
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


def _cropped_points(scene, line, ev):
    """Test the recorded PNG positions before a rotation can put them back inside the canvas."""
    box = getattr(scene.image, "_source_box", None)
    if box is None:
        return set()
    left, top, right, bottom = box
    j = line.drawn_events.index(ev)
    suffix = (line.index, j, line.branch) if line.branch else (line.index, j)
    return {name[0] for name, xy in zip(scene.points["names"], scene.points["xy"], strict=True)
            if name[1:] == suffix and not (left <= xy[0] < right and top <= xy[1] < bottom)}


def _point(scene, data, point, window, key, cropped):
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
    if key in cropped:
        return _mask("hidden", "outside_source")
    if key in ("start", "end"):
        evidence = _region(scene, data, *sorted(window), contact=window[1])
    else:
        evidence = _region(scene, data, *window, center=point["temperature_C"])
    if point["covered"] and evidence["use"]:
        return _mask("review", "cover_at_target")
    if evidence["use"] and key in ("peak", "tg"):
        erased = center_erased(scene, data, point["temperature_C"])
        if erased is None:
            return _mask("review", "unverified_replay")
        if erased:
            return _mask("review", "missing_center_stroke")
    return evidence


def _physical(mask, issue, annotation=False):
    if annotation and not mask["use"]:
        return _mask("review", "possible_printed_value")
    if issue and mask["use"]:
        return _mask("review", issue)
    return mask.copy()


def _title_fields(spec, shown, lost=()):
    """Only real fields with their units count. A substance may contain numbers or escaped braces."""
    title = spec.title
    if not shown or title is None or title.override is not None:
        return {}
    if shown.replace("\n", " ") != title.text(spec.numbers).replace("\n", " "):
        return {}
    parts = list(Formatter().parse(title.template))
    values = title.fields(spec.numbers)
    units = {"masses": "mg", "rates": "K/min"}
    fields, i = {}, 0
    for (literal, name, fmt, conversion), (tail, *_) in zip(parts, parts[1:]):
        i += len(literal)
        if name is None:  # an escaped brace in a substance name
            continue
        end = i + len(values[name])
        if name in units and not fmt and not conversion:
            unit = " " + units[name]
            if tail in (unit, unit + ", ") and not any(i <= pos < end + len(unit) for pos in lost):
                fields[name] = values[name]
        i = end
    return fields


def _drawn_form(scene, key):
    run = scene.runs.get(key)
    if run and run.applied:
        forms = run.values.get("form", ())
        if len(forms) == 1 and forms[0] in run.mutator.params["form"].options:
            return forms[0]
    return None


def _label_matches(scene, line, artist, expected, per_curve=False):
    if artist is None or artist.get_text().replace("\n", " ") != expected:
        return False
    owner = (line.index, None, 0) if per_curve or len(scene.curves) == 1 else (None, None, None)
    if scene.texts.owner_detail(artist) != owner:
        return False
    if per_curve and artist.axes is not (line.parent or line).handle.axes:
        return False
    return artist in scene.texts.artists("other" if per_curve else "corner texts")


def _heat_calibration(scene, line, shown, lost=()):
    if scene.units.y_unit not in ("mW", "W/g", "mW/mg"):
        return "uncalibrated_heat_flow"
    fields = _title_fields(scene.spec, shown, lost)
    style = scene.spec.numbers
    needed = []
    rates = getattr(scene.texts, "rate_labels", {})
    label = rates.get(line.index, rates.get(None))
    if "rates" not in fields and label is None:
        return "unverified_scan_rate"
    if len({c.rate_K_per_min for c in scene.curves}) > 1:
        return "ambiguous_scan_rate"
    rate = style.format(line.rate_K_per_min, "g")
    if float(rate.replace(",", ".")) != line.rate_K_per_min:
        return "unverified_scan_rate"
    if fields.get("rates") != rate:
        unit = _drawn_form(scene, "rate-text")
        if unit is None or not _label_matches(scene, line, label, f"{rate} {unit}", per_curve=line.index in rates):
            return "unverified_scan_rate"
        needed.append((label, "unverified_scan_rate"))
    if scene.units.per_mass:
        label = getattr(scene.texts, "mass_label", None)
        if "masses" not in fields and label is None:
            return "unverified_mass"
        if len({c.mass_mg for c in scene.curves}) > 1:
            return "ambiguous_mass"
        masses = style.list_separator.join(style.format(line.mass_mg) for _ in scene.curves)
        if fields.get("masses") != masses:
            form = _drawn_form(scene, "mass-text")
            if form is None or not _label_matches(scene, line, label, form.format(m=masses)):
                return "unverified_mass"
            needed.append((label, "unverified_mass"))
    return next((reason for artist, reason in needed if not printed(scene, artist)), "")


def _heat(scene, line, ev, masks, data, windows, issue):
    if ev.truth["dH"] is None:
        return _mask("na", "not_applicable")
    area = _region(scene, data, *windows["dH"])
    if area["use"] and not all(masks[k]["use"] for k in ("left", "right", "peak")):
        area = _mask("review", "incomplete_peak")
    if area["use"] and not issue:
        issue = _heat_calibration(scene, line, *data.calibration[2:])
    return _physical(area, issue, "event-heat" in ev.info or "result-block" in ev.info or
                     ("name-results" in scene.runs and scene.runs["name-results"].applied))


def event_masks(scene, line, ev, reference):
    """Screen points, calibrated temperatures and other applicable numbers for one event of one branch."""
    pts = reference["points"]
    blank = uniform(scene.panels[0])
    data = None if blank else stroke(scene, line)
    x, y = data.calibration[:2] if data is not None else ("unverified_replay",) * 2
    windows = _windows(line, ev, pts)
    cropped = _cropped_points(scene, line, ev)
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
            mask = _point(scene, data, pts[key], windows[key], key, cropped)
        masks[name] = mask
        annotation = ("event-temperature" in ev.info or "result-block" in ev.info or
                      ("name-results" in scene.runs and scene.runs["name-results"].applied))
        masks[name + "_C"] = _physical(mask, x, annotation and not blank and mask["state"] != "na")
    top = masks["tg" if ev.is_step else "peak"]
    masks["event_y"] = _physical(top, y)
    masks["dH"] = (_mask("hidden", "uniform_image") if blank and ev.truth["dH"] is not None else
                   _heat(scene, line, ev, masks, data, windows, x or y))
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
