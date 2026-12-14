"""Visible objects before export, at the figure's current dpi. Bounds include antialiasing and edge contact."""
from collections import defaultdict
from copy import copy
from dataclasses import dataclass

import numpy as np
from matplotlib.artist import Artist
from matplotlib.colors import to_rgba
from matplotlib.legend import Legend
from matplotlib.lines import Line2D, _mark_every_path
from matplotlib.patches import Ellipse, FancyArrowPatch, Patch, Polygon, Rectangle
from matplotlib.path import Path
from matplotlib.text import Annotation, Text
from matplotlib.transforms import Bbox

from .constructions import on_curve
from .readability import _Mark, _marks
from .texts import CORNERS, is_drawn


@dataclass(eq=False)
class Object:
    id: int
    kind: str
    panel: int
    axes: str
    artist: Artist
    box: Bbox
    mark: _Mark | None = None
    legend: Legend | None = None
    curve: int | None = None
    event: int | None = None
    branch: int | None = None
    keys: tuple[str, ...] = ()
    label: str = ""
    parent: int | None = None
    positions: np.ndarray | None = None
    size: float | None = None
    group: str | None = None

    def record(self, height):
        """Convert display pixels to continuous coordinates from the top left, once at the report boundary."""
        x, y, r, t = self.box.extents
        out = dict(id=self.id, kind=self.kind, panel=self.panel, axes=self.axes, parent=self.parent,
                   box=[float(x), float(height - t), float(r), float(height - y)], label=self.label,
                   curve=self.curve, event=self.event, branch=self.branch, keys=list(self.keys), group=self.group)
        if self.positions is not None:
            out.update(positions=[[float(u), float(height - v)] for u, v in self.positions], size=float(self.size))
        return out


def _clip(a):
    if a.get_clip_on():
        box = a.get_clip_box()
        if a.get_clip_path() is not None:
            path, transform = a.get_transformed_clip_path_and_affine()
            extent = path.get_extents(transform)
            return extent if box is None else Bbox.intersection(extent, box)
        return box


def _stroke(line, renderer, clip):
    if line.get_linestyle() == "None" or not line.get_linewidth() or not to_rgba(line.get_color())[3]:
        return
    # Clip segments, not vertices. Both ends of a visible segment can lie outside an inset.
    pad = 2 + renderer.points_to_pixels(line.get_linewidth()) / np.sqrt(2)  # allow projecting end caps
    path = line.get_transform().transform_path(line.get_path())
    path = path.cleaned(clip=clip.padded(pad).extents if clip is not None else None, remove_nans=True, simplify=False)
    ends = np.flatnonzero(path.codes == Path.LINETO)
    if len(ends):
        points = path.vertices[np.r_[ends - 1, ends]]
        return Bbox([points.min(axis=0), points.max(axis=0)]).padded(pad)


def _markers(line, renderer, clip):
    marker = line._marker
    if not marker or line.get_markersize() <= 0:
        return None, None, None
    edge = line.get_markeredgewidth() if to_rgba(line.get_markeredgecolor())[3] else 0
    if not edge and not to_rgba(line.get_markerfacecolor())[3]:
        return None, None, None
    path = Path(line.get_xydata())
    transform = line.get_transform()
    if line.get_markevery() is not None and len(path):
        path = _mark_every_path(line.get_markevery(), path, transform, line.axes)
    points = transform.transform(path.vertices)
    points = points[np.isfinite(points).all(axis=1)]
    size = renderer.points_to_pixels(line.get_markersize())
    # Ticks extend to just one side of their anchor. The nominal marker size alone misses their tips.
    shape = marker.get_path().get_extents(marker.get_transform().scale(size))
    shape = shape.padded(2 + renderer.points_to_pixels(edge) / np.sqrt(2))
    if clip is not None:
        points = points[((points + shape.p1 >= clip.p0) & (points + shape.p0 <= clip.p1)).all(axis=1)]
    if not len(points):
        return None, None, None
    return Bbox([points.min(axis=0) + shape.p0, points.max(axis=0) + shape.p1]), points, size


def _line_parts(line, renderer):
    if not line.get_visible() or line.get_alpha() == 0:
        return None, None, None, None
    clip = _clip(line)
    stroke = _stroke(line, renderer, clip)
    markers, points, size = _markers(line, renderer, clip)
    if clip is not None:
        if stroke is not None:
            stroke = Bbox.intersection(stroke, clip)
        if markers is not None:
            markers = Bbox.intersection(markers, clip)
    return stroke, markers, points, size


def _patch(a, renderer):
    if not a.get_visible() or a.get_alpha() == 0:
        return
    edge = a.get_linewidth() if a.get_edgecolor()[3] else 0
    if not edge and not a.get_facecolor()[3] and not a.get_hatch():
        return
    box = a.get_window_extent(renderer).padded(2 + renderer.points_to_pixels(edge) / np.sqrt(2))
    clip = _clip(a)
    return Bbox.intersection(box, clip) if clip is not None else box


_AXIS_KEYS = {"right": "right-scale", "mass": "second-quantity", "zoom": "zoom-panel",
              "inset": "inset", "inset-other": "inset-other", "zoom-fragment": "zoom-fragment"}
_CURVE_KEYS = ("curve-thickness", "curve-dash", "curve-colors", "line-breaks")
_NONE = (None, None, None)


def _decorations(scene):
    """Unregistered decorations. Match the exact points and coordinate transform on the recorded axes."""
    found = defaultdict(set)

    def match(ax, xy, key, owner, transform=None, area=False):
        transform = ax.transData if transform is None else transform
        if area:
            candidates = [(a, a.get_xy()[[0, -2]]) for a in ax.patches
                          if isinstance(a, Polygon) and len(a.get_xy()) > 1]
        else:
            candidates = [(a, a.get_xydata()) for a in ax.lines if a not in scene.line_handles]
        hits = [a for a, points in candidates if a.get_transform() is transform and np.array_equal(points, xy)]
        if len(hits) == 1:
            found[hits[0]].add((key, owner))

    vertical = scene.runs.get("vertical-line")
    across = vertical and vertical.values.get("length") == ["edge to edge"]
    for line in (line for curve in scene.curves for line in curve.lines):
        ax = scene.axes.get(line.axes_name)
        if ax is None:
            continue
        for ev in line.drawn_events:
            owner = (line.index, ev.index, line.branch)
            for point in ev.info.get("top-mark", {}).get("at", ()):
                match(ax, [point], "top-mark", owner)
            for pair in ev.info.get("tangent", {}).get("lines", ()):
                for part in ("beside", "tangent"):
                    match(ax, pair[part], "tangent", owner)
            values = ev.info.get("vertical-line", {})
            for x, ends in zip(values.get("x", ()), values.get("y_ends", ())):
                if across:
                    match(ax, [[x, 0], [x, 1]], "vertical-line", owner, ax.get_xaxis_transform())
                else:
                    match(ax, [[x, ends[0]], [x, ends[1]]], "vertical-line", owner)
            for ends in ev.info.get("peak-limits", {}).get("ends_C", ()):
                for point in zip(*on_curve(scene, line, ends)):
                    match(ax, [point], "peak-limits", owner)
            chords = ev.info.get("peak-line", {}).get("ends_C", ())
            for ends in chords:
                match(ax, np.column_stack(on_curve(scene, line, ends)), "peak-line", owner)
            for ends in ev.info.get("area-hatch", {}).get("ends_C", ()):
                points = np.column_stack(on_curve(scene, line, ends))
                match(ax, points, "area-hatch", owner, area=True)
                if ends not in chords:  # an identical chord belongs to peak-line
                    match(ax, points, "area-hatch", owner)
    run = scene.runs.get("horizontal-line")
    if run and run.values.get("y"):
        i, y = run.values.get("curve", [None])[0], run.values["y"][0]
        ax = scene.axes["main" if i is None else scene.curves[i].axes_name]
        owner = _NONE if i is None else (i, None, 0)
        match(ax, [[0, y], [1, y]], "horizontal-line", owner, ax.get_yaxis_transform())
    run = scene.runs.get("region-mark")
    if run and run.values.get("region"):
        owner = _selected_event(scene, "region-mark")
        ax = scene.axes[scene.curves[owner[0]].lines[owner[2]].axes_name]
        x, y, w, h = run.values["region"][0]
        rectangle = run.values["shape"] == ["rectangle"]
        origin = (x - w / 2, y - h / 2) if rectangle else (x, y)
        regions = [a for a in ax.patches if isinstance(a, Rectangle if rectangle else Ellipse)
                   and a.get_data_transform() is ax.transData and (a.get_width(), a.get_height()) == (w, h)
                   and (a.get_xy() if rectangle else a.get_center()) == origin]
        if len(regions) == 1:
            found[regions[0]].add(("region-mark", owner))
    return {a: next(iter(matches)) for a, matches in found.items() if len(matches) == 1}


def _selected_event(scene, key):
    run = scene.runs.get(key)
    event = run and run.values.get("event", [None])[0]
    if event:
        curve, branch, ev = event
        return curve, ev, branch
    return _NONE


def _leaders(scene):
    """Some hooks draw an empty annotation separately. Require one match for the registered anchor."""
    links = defaultdict(list)

    def link(ax, key, parent, owner, matches):
        hits = [a for a in ax.texts if isinstance(a, Annotation) and not a.get_text()
                and a.arrow_patch is not None and matches(a)]
        if len(hits) == 1:
            links[hits[0]].append((key, parent, owner))

    run = scene.runs.get("name-place")
    if run and run.values.get("place") == ["aside with a line"]:
        for text in scene.texts._added["curve names"]:
            if isinstance(text, Annotation) and scene.texts.owner(text)[0] is not None:
                link(text.axes, "name-place", text, scene.texts.owner_detail(text),
                     lambda a: a.xycoords == "data" and a.anncoords == "offset points"
                     and a.xy == text.xy and a.xyann == text.xyann)
    for key in ("inset", "zoom-fragment"):
        run = scene.runs.get(key)
        if not run or key not in scene.axes or run.values.get("arrow") != ["yes"]:
            continue
        values = run.values
        owner = _selected_event(scene, key)
        source = scene.axes[scene.curves[owner[0]].lines[owner[2]].axes_name]
        if key == "inset" and values.get("arrow_drawn") == [True]:
            x0, y0, x1, y1 = values["places"][0][CORNERS.index(values["corner"][0])]
            link(scene.axes["main"], key, scene.axes[key], owner,
                 lambda a: a.xycoords is source.transData and a.anncoords == "axes fraction"
                 and (a.xyann[0] in (x0, x1) or a.xyann[1] in (y0, y1)))
        if key == "zoom-fragment" and values.get("box"):
            # The final hook can slide the start along the near edge of the fragment.
            x0, y0, x1, y1 = values["box"][0]
            link(source, key, scene.axes[key], owner, lambda a: a.xycoords == a.anncoords == "data"
                 and x0 <= a.xyann[0] <= x1 and a.xyann[1] in (y0, y1))
    return {a: links[a][0] for a in links if len(links[a]) == 1}


def _copy_owner(scene, name, line, handles):
    """Zoom views repeat line data without a LineSpec. Transfer ownership only for an unambiguous copy."""
    if name == "zoom-fragment":
        return _selected_event(scene, name)
    if name in ("inset", "zoom"):
        matches = {owner for h, owner in handles.items() if h.axes in scene.axes.values()
                   and np.array_equal(line.get_xydata(), h.get_xydata(), equal_nan=True)}
        if len(matches) == 1:
            return matches.pop()
    return _NONE


def _text_keys(scene, a, group, owner, directions, events):
    """Use registrations and the recorded strings on this panel, curve or event."""
    text = a.get_text()
    curve, _, _ = owner
    if group == "curve names":
        if curve is None:
            return ("names-heading",) if a in scene.texts._added[group] else ()
        keys = ["name-place", "name-color"]
        if any(c.index == curve and c.name == text for c in scene.curves):
            keys.append("name-text")
        return keys
    if group == "event texts":
        ev = events.get((scene.panel, *owner))
        if ev:
            return [k for k, values in ev.info.items() if k.startswith("event-") and text in values.get("text", ())]
    if a in directions:
        return directions[a].info.keys() & {"direction-arrow", "return-loop", "cooling"}
    if group in ("corner texts", "other") and a in scene.texts._added[group]:
        keys = []
        for key in ("panel-letter", "mass-text", "rate-text", "sample-name"):
            run = scene.runs.get(key)
            field = "name" if key == "sample-name" else "text"
            if run and text in run.values.get(field, ()):
                keys.append(key)
        if any(c.index == curve and text in c.info.get("rate-text", {}).get("text", ()) for c in scene.curves):
            keys.append("rate-text")
        if any(a in row for row in scene.texts._corner_rows.values()):
            keys.append("result-block")
        return keys
    return ()


def objects(scenes, fig, renderer):
    """Inventory a laid-out drawing without saving it. Keys are known associations, not causes of a collision."""
    marks = list(_marks(scenes, fig, renderer))
    axes = {ax: (s, name) for s in scenes for name, ax in s.axes.items()}
    decorations = {a: source for s in scenes for a, source in _decorations(s).items()}
    leaders = {a: source for s in scenes for a, source in _leaders(s).items()}
    handles = {h: (spec.curve, None, spec.branch) if spec.curve is not None else _NONE
               for s in scenes for h, spec in zip(s.line_handles, getattr(s.spec, "lines", ()))}
    branches = [(s.panel, line) for s in scenes for c in s.curves for line in c.lines]
    directions = {a: line for _, line in branches for a in line.direction_marks}
    events = {(p, line.index, ev.index, line.branch): ev for p, line in branches for ev in line.drawn_events}
    out, locations, parents, groups = [], {}, {}, {}
    figures = {s.panel: (s, s.panel, "figure", None) for s in scenes}
    annotations = []

    def add(site, kind, a, box, label="", owner=_NONE, keys=(), **kw):
        if box is None or not np.isfinite(box.extents).all():
            return
        scene, panel, name, parent = site
        active = tuple(k for k in scene.applied_keys if k in keys)
        curve, event, branch = owner
        obj = Object(len(out), kind, panel, name, a, box.frozen(), label=label, keys=active, curve=curve,
                     event=event, branch=branch, parent=kw.pop("parent", parent), **kw)
        out.append(obj)
        return obj.id

    def visit(ax, scene, panel, name, parent=None):
        if not ax.get_visible():
            return
        scene, name = axes.get(ax, (scene, name))
        meta = scene.axes_meta.get(name, {})
        panel = scene.panel or meta.get("panel", panel)
        inset = parent is not None and not meta.get("rows", False)
        key = "strips" if name.startswith("strip ") else _AXIS_KEYS.get(name)
        owner = _selected_event(scene, key) if inset and key in ("inset", "zoom-fragment") else _NONE
        ident = add((scene, panel, name, parent), "inset" if inset else "axes", ax, ax.bbox, name, owner, (key,))
        parents[ax] = ident
        site = locations[ax] = (scene, panel, name, ident)
        groups[ax.title] = "title"
        annotations.extend((site, a) for a in ax.texts if isinstance(a, Annotation) and a.arrow_patch is not None)
        if ax.axison:
            for axis in (ax.xaxis, ax.yaxis):
                if not axis.get_visible():
                    continue
                groups[axis.label], groups[axis.offsetText] = "axis labels", "tick numbers"
                locations[axis.label] = locations[axis.offsetText] = site
                for tick in axis._update_ticks():
                    if not tick.get_visible():
                        continue
                    # Matplotlib leaves .axes unset on the axis and tick labels.
                    groups[tick.label1] = groups[tick.label2] = "tick numbers"
                    locations[tick.label1] = locations[tick.label2] = site
                    label = f"{axis.axis_name} {tick.get_loc():g}"
                    for h in (tick.tick1line, tick.tick2line):
                        add(site, "tick", h, _line_parts(h, renderer)[1], label, keys=("tick-length", "tick-direction"))
                    h = tick.gridline
                    add(site, "grid", h, _line_parts(h, renderer)[0], label, keys=("grid-lines", "grid-style"))
            if ax.get_frame_on():
                for side, spine in ax.spines.items():
                    # Spine.get_window_extent also encloses the tick marks.
                    if spine.get_visible() and spine.get_linewidth() and spine.get_edgecolor()[3]:
                        box = spine.get_path().get_extents(spine.get_transform())
                        pad = 2 + renderer.points_to_pixels(spine.get_linewidth()) / 2
                        add(site, "spine", spine, box.padded(pad), side, keys=("axis-thickness", "axis-color"))

        for h in ax.lines:
            if hasattr(h, "spine") and not h.spine.get_visible():
                continue
            stroke, markers, points, size = _line_parts(h, renderer)
            owner = handles.get(h)
            if owner is None:
                owner = _copy_owner(scene, name, h, handles)
            kind = "curve" if owner[0] is not None else "line"
            label = h.get_label()
            label = label if label and not label.startswith("_") else ""
            keys = _CURVE_KEYS if kind == "curve" else ("calculated-curve",) if label == "Calculated" else ()
            source, owner = decorations.get(h, (None, owner))
            line_id = add(site, kind, h, stroke, label, owner, (*keys, key, source))
            keys = ("markers", key) if kind == "curve" else (key, source)
            add(site, "marker", h, markers, label, owner, keys, positions=points, size=size,
                parent=line_id if line_id is not None else ident)
        for a in ax.patches:
            if a in scene.texts._corner_frames.values():
                continue
            if name == "zoom-fragment" and isinstance(a, Rectangle) and a.get_data_transform() is ax.transAxes:
                # The inset reserves the background. Draw just its dashed edge for text-frame checks.
                edge = copy(a)
                edge.stale_callback = None
                edge.set_facecolor("none")
                add(site, "frame", edge, _patch(edge, renderer), name, _selected_event(scene, name), (name,))
                continue
            if isinstance(a, FancyArrowPatch):
                kind, keys = "arrow", ()
            elif a.get_hatch() or a.get_facecolor()[3]:
                kind, keys = "fill", ()
            else:
                kind, keys = "frame", ()
            source, owner = decorations.get(a, (None, _NONE))
            add(site, kind, a, _patch(a, renderer), type(a).__name__, owner, (*keys, source))
        for child in ax.child_axes:
            visit(child, scene, panel, name + " inset", ident)

    for ax in fig.axes:
        visit(ax, scenes[0], 0, "axes")
    for s in scenes:
        groups.update((a, group) for group, artists in s.texts._added.items() for a in artists)

    for m in marks:
        # Upright glyphs such as J can also overhang their advance. Give the diagnostic
        # tile the same allowance as italic text before computing its cached bounds.
        if isinstance(m.artist, Text) and m.artist.get_fontstyle() == "normal":
            m.box = m.box.padded(renderer.points_to_pixels(m.artist.get_fontsize()) / 3)
        a, box = m.artist, Bbox.from_bounds(*m.bounds)
        site = locations.get(a.axes) or locations.get(a) or figures[m.panel]
        scene = site[0]
        if isinstance(a, Legend):
            keys = ("legend-place", "legend-frame", "text-backing", "name-place")
            ident = parents[a] = add(site, "legend", a, box, "legend", keys=keys, mark=m)
            for h, t in zip(a.legend_handles, a.get_texts()):
                if isinstance(h, Patch):
                    add(site, "legend-sample", h, _patch(h, renderer), t.get_text(), scene.texts.owner_detail(t),
                        legend=a, parent=ident)
                if not isinstance(h, Line2D):
                    continue  # letter samples are already text marks
                stroke, markers, points, size = _line_parts(h, renderer)
                boxes = [b for b in (stroke, markers) if b is not None]
                if boxes:
                    owner = scene.texts.owner_detail(t)
                    keys = ("curve-thickness", "curve-dash", "curve-colors") if owner[0] is not None else ()
                    if markers is not None and owner[0] is not None:
                        keys += ("markers",)
                    add(site, "legend-sample", h, Bbox.union(boxes), t.get_text(), owner, keys,
                        legend=a, parent=ident, positions=points, size=size)
        elif isinstance(a, Text):
            if not to_rgba(a.get_color(), a.get_alpha())[3]:
                continue
            owner = scene.texts.owner_detail(a)
            group = groups.get(a, "curve names" if m.legend else "other")
            keys = _text_keys(scene, a, group, owner, directions, events)
            if m.axes == "zoom-fragment":
                owner, keys = _selected_event(scene, m.axes), ("zoom-fragment",)
            ident = parents[a] = add(site, "text", a, box, a.get_text(), owner, keys, mark=m, legend=m.legend,
                                     group=group, parent=parents.get(m.legend, site[3]))
            patch = a.get_bbox_patch()
            if patch is not None:
                add(site, "backing", patch, _patch(patch, renderer), a.get_text(), owner, ("text-backing",),
                    legend=m.legend, parent=ident)
        else:
            add(site, "frame", a, box, "table frame", keys=("result-block",), mark=m)

    # An empty annotation can still draw an arrow. It has no entry in the text inventory.
    for site, a in annotations:
        scene, _, _, ident = site
        if not a.get_visible() or not is_drawn(a.get_window_extent(renderer)):
            continue
        owner = scene.texts.owner_detail(a)
        keys = ("event-arrow",) if owner[1] is not None else ()
        parent = parents.get(a, ident)
        if a in directions:
            line = directions[a]
            owner, keys = (line.index, None, line.branch), ("direction-arrow",)
        elif a in leaders:
            key, target, owner = leaders[a]
            keys, parent = (key,), parents.get(target, ident)
        add(site, "arrow", a.arrow_patch, _patch(a.arrow_patch, renderer), a.get_text(), owner, keys, parent=parent)
    return out
