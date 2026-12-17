"""Extrapolated DSC boundaries on one recorded line and their order on the final raster."""
import math

import numpy as np

from ._bench import generator

POINTS = ("onset", "peak", "tg")
ROLES = ("start", "end")
SIDES = ("left", "right")


def _intersections(line, ev):
    """Temperatures (°C) and baseline levels (W/g, relative to the curve without this event), in recording order.

    The generator knows the isolated profile. On a peak use the existing onset and apply exactly the same
    construction from the opposite edge. On a step one tangent intersects both end levels of that profile.
    """
    T, dev = line.fine, ev.profile(line.fine)
    if line.direction == "cooling":
        T, dev = T[::-1], dev[::-1]
    if not ev.is_step:
        # peak_answers takes an ascending grid. Reverse the recording, negating T on a heating line.
        sign = -1 if line.direction == "heating" else 1
        end = None
        # A plateau can reach the far edge even when the first maximum is interior in recording order.
        if 0 < np.argmax(np.abs(dev[::-1])) < len(T) - 1:
            with np.errstate(divide="ignore", invalid="ignore"):
                answer = sign * generator.peak_answers(sign * T[::-1], dev[::-1])["onset_C"]
            if math.isfinite(answer):
                end = answer
        return (ev.truth["onset_C"], end), (0., 0.)
    slope = np.gradient(dev, T)
    i = int(np.argmax(np.abs(slope)))
    if not (math.isfinite(slope[i]) and slope[i] != 0 and 0 < i < len(T) - 1):
        return (None, None), (None, None)
    levels = (dev[0], dev[-1])
    return tuple(float(T[i] + (level - dev[i]) / slope[i]) for level in levels), levels


def temperatures(line, ev):
    """Item 79 prints the very same temperatures that define the reference."""
    (start, end), _ = _intersections(line, ev)
    if ev.is_step:
        return {"start": start, "middle": ev.truth["tg_C"], "end": end}
    return {"start": start, "top": ev.truth["peak_C"], "end": end}


def in_recording(line, t):
    return bool(line.T[0] <= t <= line.T[-1])


def in_break(line, t_C):
    """1 inside an open break, 0 outside, None for a missing point or when breaks are off."""
    curve = line.parent or line
    if t_C is None or "line-breaks" not in curve.info:
        return None
    gaps = curve.info["line-breaks"]["gaps_C"][0]
    return int(any(a < t_C < b for a, b in gaps))


def plot_points(units, line, ev, *, recording):
    """Record only points on the observed grid. A drawing annotation can still need a layout anchor outside
    it: evaluate the synthetic profile there, never extend the edge sample as a constant."""
    top = "tg" if ev.is_step else "peak"
    values = {top: ev.truth[f"{top}_C"]}
    levels = {}
    if recording:
        bounds, offsets = _intersections(line, ev)
        ev.boundary_C = dict(zip(ROLES, bounds))
        values.update(ev.boundary_C)
        levels.update(zip(ROLES, offsets))
    if not ev.is_step:
        values["onset"] = ev.truth["onset_C"]
        levels["onset"] = 0.
    points = {}
    baseline = None
    for kind, t in values.items():
        if t is None:
            continue
        if not in_recording(line, t):
            if recording:
                continue
            T = np.array([t])
            y = line.baseline_at(T) + line.events_at(T)
            if kind in levels:
                y -= ev.profile(T)
            ordinate = line.y_map(y)[0]
        elif kind == "onset" and "start" in points:
            points[kind] = points["start"]
            continue
        else:
            y = line.clean
            if kind in levels:
                if baseline is None:
                    baseline = line.clean - ev.profile(line.T)
                y = baseline + levels[kind]
            ordinate = np.interp(t, line.T, line.y_map(y))
        points[kind] = (units.x(t), float(ordinate))
    return points


def screen_order(start, end):
    """Assign left and right when the final x coordinates lie in distinct pixel columns."""
    for xy in (start, end):
        if xy is None or any(v is None or not math.isfinite(v) for v in xy):
            return "missing", {}
    a, b = start[0], end[0]
    if a == b:
        return "equal_x", {}
    if math.floor(a) == math.floor(b):
        return "same_column", {}
    return "ordered", dict(zip(SIDES, ROLES if a < b else ROLES[::-1]))


def _order_coordinates(scene, line, point, pts):
    """Use the recorded (x, y), or x alone when y is unobserved and both vertical edges remain vertical."""
    if point["xy_px"] is not None:
        return point["xy_px"]
    if point["in_recording"]:
        return None  # an unexpected missing pixel, not a cut recording
    key = () if line.axes_name == "main" else (line.axes_name,)
    corners = [pts.get((k, *key)) for k in ("box_tl", "box_tr", "box_br", "box_bl")]
    if any(p is None for p in corners):
        return None
    tl, tr, br, bl = corners
    if bl[0] != tl[0] or br[0] != tr[0]:
        return None
    lo, hi = scene.geometry["axes"][line.axes_name]["xlim"]
    x = scene.units.x(point["temperature_C"])
    return (tl[0] + (tr[0] - tl[0]) * (x - lo) / (hi - lo),)


def event_reference(scene, line, ev, j, pts, covered):
    """Join one event's physical truth to its final points, including applicable but unrecorded temperatures."""
    suffix = (line.index, j, line.branch) if line.branch else (line.index, j)
    points = {}
    for kind in POINTS + ROLES:
        t = ev.boundary_C[kind] if kind in ROLES else ev.truth[f"{kind}_C"]
        if t is None:
            points[kind] = None
            continue
        key = (kind, *suffix)
        p = pts.get(key)
        recorded, gap = in_recording(line, t), in_break(line, t)
        occluded = scene.points.get("occluded", {}).get(key) if p else None
        hidden = scene.points.get("uniform", False) or not (
            p and p[2] and p[3] and recorded and not gap and occluded is False)
        points[kind] = dict(temperature_C=t, plot_xy=ev.plot_points.get(kind), xy_px=p[:2] if p else None,
                            inside_box=p[2] if p else None, inside_image=p[3] if p else None,
                            in_recording=recorded, covered=covered.get(key), in_break=gap,
                            occluded=occluded, hidden=hidden)
    issues = {k: "undefined_tangent" for k in ROLES if points[k] is None}
    if issues:
        order, sides = "undefined_tangent", {}
    else:
        order, sides = screen_order(*(_order_coordinates(scene, line, points[k], pts) for k in ROLES))
    return dict(points=points, order=order, sides=sides, issues=issues)
