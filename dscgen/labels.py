"""labels.csv rows (one per drawn event) and the per-plot record (plots.jsonl, one line per plot)."""
import hashlib
import io
import json

import numpy as np
from PIL import Image

from .boundaries import POINTS, ROLES, SIDES, event_reference

# cnn_reader/gen_events.COLUMNS (which holds gen_data.COLUMNS) with the curve's direction of recording, then the event
# points and axes corners in pixels of the final image, each with its two flags, the image size, and the units drawn.
CORNERS = ("box_tl", "box_tr", "box_br", "box_bl")
AREA_FIELDS = ("area_px2", "area_frac", "area_axes_frac")
FLAGS = ("inside_box", "inside_image")
VISIBILITY_POLICY = "opaque-blocks-v1"
VISIBILITY = ("hidden",)
BOUNDARY_FIELDS = ("x", "y", *FLAGS, "covered", "in_break", *VISIBILITY)
CORE_COLUMNS = (["seed", "path", "curve", "n_curves", "event_number", "n_events", "layout", "colors", "legend",
                 "color", "label", "noise", "baseline", "event", "direction", "convention", "units", "style",
                 "mass_mg", "onset_C", "peak_C", "dH", "tg_C", "event_y", "T_start_C",
                 "xlim0", "xlim1", "ylim0", "ylim1", "ax_left", "ax_bottom", "ax_w", "ax_h", "W", "H",
                 "y_offset_text", "x_step", "y_step"]
                + [f"{name}_{part}" for name in POINTS + CORNERS for part in ("x", "y") + FLAGS]
                + ["img_W", "img_H", "x_unit", "y_unit", "branch", "axis", "panel", "rate_K_per_min",
                   "noise_sigma"]
                + [f"{name}_covered" for name in POINTS]
                + [f"{name}_{flag}" for name in POINTS for flag in VISIBILITY]
                + ["event_index", "event_direction", "event_sign", "start_C", "end_C", "boundary_order"]
                + [f"{name}_in_recording" for name in POINTS + ROLES]
                + [f"{role}_{part}" for role in ROLES for part in BOUNDARY_FIELDS]
                + [f"{side}_{part}" for side in SIDES for part in ("recording_role", "C", *BOUNDARY_FIELDS)]
                + ["layout_warning", *AREA_FIELDS])
TOLERANCE_PX = 1e-6  # points on the box edge, the corners themselves included, count as inside it


def columns(mutators):
    """The core columns and every registered mutator's own, in item order: the same header for every config.
    discover() has made sure no column is declared twice."""
    return CORE_COLUMNS + [col for m in mutators.values() for col in m.columns]


def inside_box(xy, box):
    """Whether pixel points (N, 2) lie in the quadrilateral box (tl, tr, br, bl), as the image stage left it: on the
    inner side of all four edges (the box stays convex under the image changes: crops, pads, rotations, stretches)."""
    xy, box = np.asarray(xy, float).reshape(-1, 2), np.asarray(box, float)
    a, b = box, np.roll(box, -1, axis=0)
    cross = ((b[:, 0] - a[:, 0])[None] * (xy[:, 1:2] - a[:, 1][None])
             - (b[:, 1] - a[:, 1])[None] * (xy[:, 0:1] - a[:, 0][None]))
    lengths = np.hypot(b[:, 0] - a[:, 0], b[:, 1] - a[:, 1])[None]
    dist = cross / lengths  # signed distance from each edge; tl -> tr -> br -> bl runs clockwise on screen (y down)
    return np.all(dist >= -TOLERANCE_PX, axis=1) | np.all(dist <= TOLERANCE_PX, axis=1)


def inside_image(xy, size):
    """Whether pixel points (N, 2) fall on a pixel of the image: 0 ≤ x < W and 0 ≤ y < H."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    return (xy[:, 0] >= 0) & (xy[:, 0] < size[0]) & (xy[:, 1] >= 0) & (xy[:, 1] < size[1])


def final_points(scene):
    """Pixel points after the image stage, by name: ("box_tl",) or (kind, curve, event_number) ->
    (x, y, inside_box, inside_image). inside_box is judged against the box of the point's axes: the main box, or the
    box of an axes with rows, named ("box_tl", axes)."""
    names = scene.points["names"]
    span = scene.points.get("span")  # a panel's points among the figure's
    xy = scene.image.xy if span is None else scene.image.xy[span[0]:span[1]]
    of_axes = scene.points.get("axes", ["main"] * len(names))
    boxes = {}
    for a in set(of_axes):
        key = (lambda corner: (corner,)) if a == "main" else (lambda corner, a=a: (corner, a))
        if all(key(corner) in names for corner in CORNERS):
            boxes[a] = [xy[names.index(key(corner))] for corner in CORNERS]
    in_box = np.array([inside_box(p, boxes.get(a, boxes["main"]))[0] for p, a in zip(xy, of_axes)], bool)
    in_image = inside_image(xy, scene.image.size)
    return {name: (float(p[0]), float(p[1]), bool(b), bool(i)) for name, p, b, i in zip(names, xy, in_box, in_image)}


def covered_points(scene):
    """Whether each event point (including tangent intersections) has a geometric cover: its pixel on the final image
    lies inside a box drawn over the plot (a legend, an inset, a registered text), whose corners the image stage moved
    with the points (draw.add_covers)."""
    names = scene.points["names"]
    span = scene.points.get("span")
    xy = scene.image.xy if span is None else scene.image.xy[span[0]:span[1]]
    at = {name: i for i, name in enumerate(names)}
    covers = [[xy[at[(f"cover_{corner}", k)]] for corner in ("tl", "tr", "br", "bl")]
              for k in sorted({name[1] for name in names if name[0] == "cover_tl"})]
    return {name: any(inside_box(xy[i], quad)[0] for quad in covers)
            for name, i in at.items() if name[0] in POINTS + ROLES}


def _panel(scene, axis):
    return scene.panel if len(scene.panels) > 1 else scene.axes_meta.get(axis, {}).get("panel", 0)


def _area_scales(scene, line, pts):
    """Factors from the isolated profile integral to the final pixel, image and axes areas."""
    axis = scene.geometry["axes"][line.axes_name]
    if not axis["rows"] and line.source is None:
        return None
    suffix = () if line.axes_name == "main" else (line.axes_name,)
    tl, tr, bl = (pts[(name, *suffix)][:2] for name in ("box_tl", "box_tr", "box_bl"))
    # The two mapped edges span a parallelogram even after rotation and nonuniform resizing.
    box = abs((tr[0] - tl[0]) * (bl[1] - tl[1]) - (tr[1] - tl[1]) * (bl[0] - tl[0]))
    x0, x1 = axis["xlim"]
    y0, y1 = axis["ylim"]
    # The line's affine map includes mass, units, gain and sign. Vertical shifts cancel.
    low, high = line.y_map(np.array([0., 1.]))
    span = abs((x1 - x0) * (y1 - y0))
    w, h = scene.image.size
    if not (box > 0 and span > 0 and w > 0 and h > 0 and np.isfinite([box, span, low, high]).all()):
        raise ValueError(f"invalid area scale on axes {line.axes_name!r}")
    fraction = abs(float(high - low)) / span
    pixels = fraction * box
    return pixels, pixels / (w * h), fraction


def _labels(scene):
    """After encoding, evaluate each event's geometry once for both the table and the plot record."""
    figure = scene.panels[0]
    if figure._labels is None:
        panels = []
        with Image.open(io.BytesIO(figure.output)) as raster:
            rgb = raster if raster.mode in ("RGB", "RGBA") else raster.convert("RGB")
            uniform = all(lo == hi for lo, hi in rgb.getextrema()[:3])
        for panel in figure.panels:
            panel.points["uniform"] = uniform
            pts, covered = final_points(panel), covered_points(panel)
            events, hidden = {}, {}
            for curve in [*panel.curves, *panel.appearances]:
                for line in curve.lines:
                    scales = _area_scales(panel, line, pts)
                    for j, ev in enumerate(line.drawn_events):
                        ref = event_reference(panel, line, ev, j, pts, covered)
                        for kind, point in ref["points"].items():
                            if point is not None:
                                key = (kind, line.index, j) + ((line.branch,) if line.branch else ())
                                hidden[key] = point["hidden"]
                        for k, field in enumerate(AREA_FIELDS):
                            ref[field] = None if ev.is_step or scales is None else ev.profile_area * scales[k]
                        events[ev] = dict(event_number=j, reference=ref)
            panels.append(dict(pts=pts, covered=covered, hidden=hidden, events=events))
        figure._labels = panels
    return figure._labels[scene.panel]


def axes_columns(scene, name, pts):
    """The columns that describe the axes a row's curve is drawn on: limits, position, offset text, tick steps, box
    corners with their flags, axis name and panel. For the main axes the limits and position are those captured as
    gen_data captures them."""
    g = scene.geometry
    a = g["axes"].get(name, g["axes"]["main"]) if "axes" in g else None
    if name == "main" or a is None:
        cols = dict(xlim0=g["xlim"][0], xlim1=g["xlim"][1], ylim0=g["ylim"][0], ylim1=g["ylim"][1],
                    ax_left=g["pos"][0], ax_bottom=g["pos"][1], ax_w=g["pos"][2], ax_h=g["pos"][3],
                    y_offset_text=g["y_offset_text"], x_step=g["x_step"], y_step=g["y_step"])
        key = lambda corner: (corner,)  # noqa: E731
    else:
        cols = dict(xlim0=a["xlim"][0], xlim1=a["xlim"][1], ylim0=a["ylim"][0], ylim1=a["ylim"][1],
                    ax_left=a["pos"][0], ax_bottom=a["pos"][1], ax_w=a["pos"][2], ax_h=a["pos"][3],
                    y_offset_text=a["y_offset_text"], x_step=a["x_step"], y_step=a["y_step"])
        key = lambda corner: (corner, name)  # noqa: E731
    for corner in CORNERS:
        cols.update(zip([f"{corner}_{part}" for part in ("x", "y") + FLAGS], pts[key(corner)]))
    return dict(cols, axis=name, panel=_panel(scene, name))


def rows(scene, path, cols, *, include_appearances=False):
    """One row per drawn event, the rows of a plot together. A plot without drawn events has no row; a row stays when
    its points fall outside the box or the image (see the flags). For a figure with panels, the rows of every panel,
    panel by panel: each with its own curves, knobs and axes columns, `panel` its index, and the label values set at
    the image stage. Set include_appearances to append repeated and calculated signals within each panel."""
    figure = scene.panels[0]
    out = []
    for s in figure.panels:
        out += _scene_rows(s, path, cols, {} if s is figure else figure.figure_extra, include_appearances)
    return out


def _scene_rows(scene, path, cols, figure_extra, include_appearances=False):
    both = sorted(set(scene.extra) & set(figure_extra))
    if both:
        raise KeyError(f"label column {both[0]!r} is filled by both panel {scene.panel} and the image stage")
    g, k, lay = scene.geometry, scene.knobs, scene.layout
    labels = _labels(scene)
    pts, covered = labels["pts"], labels["covered"]
    W_img, H_img = scene.image.size
    warnings = getattr(scene.panels[0], "layout_warnings", None)
    plot = dict(seed=scene.seed, path=path, n_curves=len(scene.curves), layout=lay.get("layout", ""),
                layout_warning=None if warnings is None else int(bool(warnings)),
                colors=lay.get("colors", ""), legend=bool(lay.get("legend", False)),
                convention=k["convention"], units=k["units"], style=k["style"],
                W=g["size"][0], H=g["size"][1], img_W=W_img, img_H=H_img, x_unit=scene.units.x_unit,
                y_unit=scene.units.y_unit, **scene.extra, **figure_extra)
    out = []
    curves = [*scene.curves, *scene.appearances] if include_appearances else scene.curves
    for c in curves:
        for line in c.lines:  # the curve, then its branches
            axes = line.axes_name if line.branch else c.axes_name
            if line.source is None and not scene.axes_meta.get(axes, {"rows": True})["rows"]:
                continue  # a line on an axes without rows
            out += line_rows(scene, c, line, dict(plot, **axes_columns(scene, axes, pts)), pts, cols, covered)
    return out


def noise_sigma(line):
    """The noise sd of a curve (or branch) as the curve stage set it, as a share of the height of its curve's highest
    event: 0.005, 0.02 or 0.05 for the base knob levels. Rounded to 12 significant digits: the sd is the share times
    the height, and dividing back loses the last bit (0.05000000000000001)."""
    base = getattr(line, "source", None) or line
    return float(f"{line.noise_sd / (base.parent or base).highest.height:.12g}")


def _boundary_fields(row, name, point):
    row[f"{name}_C"] = point["temperature_C"]
    row[f"{name}_x"], row[f"{name}_y"] = point["xy_px"] or (None, None)
    for flag in FLAGS + ("in_break", *VISIBILITY):
        row[f"{name}_{flag}"] = point[flag]
    row[f"{name}_covered"] = int(point["covered"]) if point["covered"] is not None else None


def line_rows(scene, c, line, plot, pts, cols, covered=None):
    """Rows of the drawn events of one line of curve c: the curve itself or one of its branches. covered: the event
    points' covered flags (covered_points), computed if not given."""
    covered = covered_points(scene) if covered is None else covered
    out = []
    drawn = line.drawn_events
    for j, ev in enumerate(drawn):
        for a, b, names in ((scene.extra, line.extra, "the plot and the curve"), (scene.extra, ev.extra,
                            "the plot and the event"), (line.extra, ev.extra, "the curve and the event")):
            both = sorted(set(a) & set(b))
            if both:
                raise KeyError(f"label column {both[0]!r} is filled by both {names} (curve {c.index})")
        t = ev.truth
        top = ev.plot_points.get("tg" if ev.is_step else "peak")
        row = dict(plot, curve=c.index, branch=line.branch, event_number=j, n_events=len(drawn),
                   color=line.color or c.color, label=c.label, noise=line.noise, baseline=line.baseline,
                   event=ev.kind, event_index=ev.index, event_direction=ev.direction, event_sign=ev.sign,
                   direction=line.direction, mass_mg=line.mass_mg,
                   rate_K_per_min=line.rate_K_per_min, noise_sigma=noise_sigma(line), onset_C=t["onset_C"],
                   peak_C=t["peak_C"], dH=t["dH"], tg_C=t["tg_C"], event_y=top[1] if top else None,
                   T_start_C=float(scene.window.start), **line.extra, **ev.extra)  # the window's cold end
        for kind in POINTS:
            name = (kind, c.index, j) if not line.branch else (kind, c.index, j, line.branch)
            row.update(zip([f"{kind}_{part}" for part in ("x", "y") + FLAGS], pts.get(name, (None,) * 4)))
            row[f"{kind}_covered"] = int(covered[name]) if name in covered else None
        ref = _labels(scene)["events"][ev]["reference"]
        row.update({name: ref[name] for name in AREA_FIELDS})
        row["boundary_order"] = ref["order"]
        for kind, point in ref["points"].items():
            row[f"{kind}_in_recording"] = point["in_recording"] if point else None
            if kind in POINTS and point is not None:
                for flag in VISIBILITY:
                    row[f"{kind}_{flag}"] = point[flag]
            if kind in ROLES and point is not None:
                _boundary_fields(row, kind, point)
        for side, role in ref["sides"].items():
            row[f"{side}_recording_role"] = role
            _boundary_fields(row, side, ref["points"][role])
        unknown = set(row) - set(cols)
        if unknown:
            raise KeyError(f"label values without a declared column: {sorted(unknown)}")
        out.append({col: row.get(col) for col in cols})
    return out


def _plain(x):
    """JSON-ready values: numpy scalars and arrays as Python numbers and lists."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    return x


def record(scene, path, *, include_appearances=False):
    """Everything drawn for one plot: knobs, window, mutator calls, rules, drawn values, curves and events (with their
    info dicts), layout, units, geometry and image. A multi-panel record describes panel 0 and includes "grid"
    (rows, columns) and "panels". Each further panel has its index and number of tries and omits seed, path and image."""
    figure = scene.panels[0]
    out = _scene_record(figure, path)
    out["image"]["table"] = "all" if include_appearances else "measured"
    out["layout_warnings"] = _plain(getattr(figure, "layout_warnings", None))
    cfg = json.dumps(_plain(figure.cfg.to_dict()), ensure_ascii=False, sort_keys=True, allow_nan=False,
                     separators=(",", ":")).encode()
    out["config_sha256"] = hashlib.sha256(cfg).hexdigest()
    out["image"]["sha256"] = hashlib.sha256(figure.output).hexdigest()
    out["scene_id"] = f'{figure.seed}-{out["config_sha256"]}-{out["image"]["sha256"]}'
    if len(figure.panels) > 1:
        out["grid"] = list(figure.grid)
        out["panels"] = [{"panel": s.panel, "tries": s.attempt + 1,
                          **{k: v for k, v in _scene_record(s, path).items() if k not in ("seed", "path", "image")}}
                         for s in figure.panels[1:]]
    return out


def _scene_record(scene, path):
    from .appearances import POLICY, provenance
    w = scene.window
    labels = _labels(scene)

    def line_record(c):
        events = [{"index": ev.index, "type": ev.kind, "drawn": ev.drawn, "direction": ev.direction, "sign": ev.sign,
                   **{q: ev.p.get(q) for q in ("event_C", "height", "width_K", "skew", "offset", "slope", "bow",
                                               "noise_sd")},
                   "truth": ev.truth, "plot_points": ev.plot_points, "extra": ev.extra, "info": ev.info,
                   "provenance": provenance(scene.panel, c, ev) if ev.drawn else None,
                   **labels["events"].get(ev, {"event_number": None, "reference": None})}
                  for ev in c.events]
        return {"index": c.index, "branch": c.branch, "axis": c.axes_name, "panel": _panel(scene, c.axes_name),
                "noise": c.noise, "baseline": c.baseline,
                "direction": c.direction, "rate_K_per_min": c.rate_K_per_min, "mass_mg": c.mass_mg, "count": c.count,
                "n_events": len(c.drawn_events),
                "noise_sd": c.noise_sd, "noise_sigma": noise_sigma(c), "shift_W_per_g": c.shift, "color": c.color,
                "name": c.name,
                "label": c.label, "T_start_C": c.T[0], "T_end_C": c.T[-1], "n_points": c.T.size,
                "extra": c.extra, "info": c.info, "events": events}

    curves = [{**line_record(c), "branches": [line_record(b) for b in c.branches]} for c in scene.curves]
    appearances = [{**line_record(c), "branches": [line_record(b) for b in c.branches]} for c in scene.appearances]
    rates = [c.rate_K_per_min for c in scene.curves]
    points = [{"name": "_".join(map(str, name)), "x": x, "y": y, "inside_box": b, "inside_image": i,
               "covered": labels["covered"].get(name),
               "hidden": labels["hidden"].get(name), "original_xy_px": orig, "axis": axis}
              for (name, (x, y, b, i)), orig, axis in zip(labels["pts"].items(), scene.points["xy"],
                                                          scene.points["axes"], strict=True)]
    return _plain({
        "seed": scene.seed, "path": path, "knobs": scene.knobs, "mass_mg": scene.mass_mg,
        "rate_K_per_min": rates[0] if len(set(rates)) == 1 else rates,  # from the curves, one value if all equal
        "window": {"mid_C": w.mid, "width_K": w.width, "start_C": w.start, "step_K": w.step},
        "applied_keys": scene.applied_keys, "rules": scene.rules.record(),
        "mutators": {key: {"applied": run.applied, **run.values} for key, run in scene.runs.items()},
        "n_curves": len(scene.curves), "curves": curves, "appearances": appearances, "layout": scene.layout,
        "units": {"x": scene.units.x_unit, "y": scene.units.y_unit, "per_mass": scene.units.per_mass,
                  "y_factor": scene.units.y_factor, "exo_up": scene.units.exo_up, "truth_T": "°C", "dH": "J/g"},
        "title": scene.title_text, "names": scene.spec.names,
        "limits": {name: {"margins": lim.margins, "limits": lim.limits, "cut": lim.cut, "inverted": lim.inverted}
                   for name, lim in scene.spec.limits.items()},
        "geometry": scene.geometry, "points": points,
        "image": {"format": scene.image.format, "save_kw": scene.image.save_kw, "uniform": scene.points["uniform"],
                  "visibility": VISIBILITY_POLICY, "appearances": POLICY,
                  "W": scene.image.size[0],
                  "H": scene.image.size[1]},
        "extra": scene.extra, "info": scene.info,
    })
