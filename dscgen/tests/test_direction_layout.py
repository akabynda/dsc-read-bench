"""Final direction words in the crowded and overlaid panels of the conflict audit."""
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.transforms import Bbox

from dscgen import PlotFailed, load, make_plot
from dscgen.direction_layout import _choose
from dscgen.texts import text_box

from .test_direction_clearance import distance_to_path, drawn_path


def test_reconsider_a_word_that_blocks_both_options_for_its_neighbour():
    def at(x):
        return Bbox.from_bounds(x, 0, 4, 2), x, 0
    assert _choose({"first": [at(0), at(8)], "second": [at(1), at(2)]}, 0) == {
        "first": (8, 0), "second": (1, 0)}
    assert _choose({"first": [at(0)], "second": [at(4)]}, 0) is None


@pytest.mark.parametrize("event", [False, True])
def test_loop_words_avoid_neighbouring_branches_and_final_event_texts(event):
    cfg = (load().only(["return-loop", "curve-count", "event-number", "panels"])
           .set("curve-count", count=2).set("event-number", count=2).set("panels", rows=1, cols=2)
           .set("event-temperature", on=event))
    scene = make_plot(cfg, 5)
    assert len(scene.panels) == 2
    fig = scene.curves[0].handle.figure
    fig.set_dpi(scene.spec.dpi)
    FigureCanvasAgg(fig)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for panel in scene.panels:
        lines = [line for c in panel.curves for line in c.lines]
        assert len(lines) == 4 and sum(len(line.drawn_events) for line in lines) == 8
        events = panel.texts.artists("event texts")
        assert bool(events) == event
        fixed = [text_box(a, renderer) for a in events]
        for line in lines:
            (word,) = line.direction_marks
            assert word.get_visible() and word.get_text() == line.direction
            assert panel.texts.owner_detail(word) == (line.index, None, line.branch)
            box = text_box(word, renderer)
            assert all(word.axes.bbox.contains(*corner) for corner in box.get_points())
            assert not any(box.overlaps(obstacle) for obstacle in fixed)
            fixed.append(box)
            legend = word.axes.get_legend()
            if legend is not None:
                assert not box.overlaps(legend.get_window_extent(renderer))
            center = box.get_points().mean(axis=0)
            for other in lines:
                path = drawn_path(other)
                assert not path.intersects_bbox(box.padded(other.handle.get_linewidth() * fig.dpi / 144), False)
                if line.index == other.index or not event:
                    assert distance_to_path(center, drawn_path(line)) <= distance_to_path(center, path) + 0.5


@pytest.mark.parametrize("seed,ticks", [(400002752, False), (400002752, True), (400002753, False),
                                         (400002754, False)])
def test_pilot86_rejects_occluded_words_without_changing_the_canvas(seed, ticks):
    cfg = (load().only(["cooling", "curve-count", "event-number"])
           .set("curve-count", count=13).set("event-number", count=[0, 8])
           .set("tick-direction", on=ticks))
    with pytest.raises(PlotFailed, match=r"panel 0: .*direction word"):
        make_plot(cfg, seed)


def test_pilot86_fits_all_words_with_clear_leaders():
    import numpy as np
    from matplotlib.backends.backend_agg import RendererAgg
    from matplotlib.path import Path

    cfg = (load().only(["cooling", "curve-count", "event-number"])
           .set("curve-count", count=13).set("event-number", count=[0, 8])
           .set("tick-direction", on=False))
    scene = make_plot(cfg, 400002755)
    lines = scene.curves
    assert scene.image.size == (1050, 675)
    assert len(lines) == 13 and sum(len(line.events) for line in lines) == 48
    assert sum(line.count for line in lines) == 45 and all(len(line.drawn_events) == line.count for line in lines)
    ax = lines[0].handle.axes
    fig = ax.figure
    FigureCanvasAgg(fig)
    leaders = [h for h in ax.lines if h not in [line.handle for line in lines]]
    for dpi in (fig.dpi, scene.spec.dpi):
        fig.set_dpi(dpi)
        fig.canvas.draw()
        renderer = RendererAgg(*fig.bbox.size, dpi)
        paths = [drawn_path(line) for line in lines]
        for line in lines:
            line.handle.draw(renderer)
        strokes = np.asarray(renderer.buffer_rgba())[:, :, 3].copy()
        boxes, detached = [], {}
        for i, line in enumerate(lines):
            word, = line.direction_marks
            assert word.get_visible() and word.get_text() == line.direction and word.get_color() == line.color
            assert scene.texts.owner_detail(word) == (i, None, 0)
            renderer.clear()
            word.draw(renderer)
            pixels = np.asarray(renderer.buffer_rgba())[:, :, 3]
            assert np.any(pixels)
            # At export even the outer antialiased edges must be separate.
            assert not np.any((pixels >= (1 if dpi == scene.spec.dpi else 128)) & (strokes > 0))
            box = text_box(word, renderer)
            assert all(ax.bbox.contains(*xy) for xy in box.get_points())
            assert not any(box.overlaps(other) for other in boxes)
            boxes.append(box)
            for j, other in enumerate(lines):
                gap = (other.handle.get_linewidth() / 2 + (6 if i == j else 0)) * dpi / 72
                assert not paths[j].intersects_bbox(box.padded(gap - 1e-6), False)
            # Look just inside the recorded range for a stroke between the word and its own start.
            heating = line.direction == "heating"
            start = paths[i].vertices[0 if heating else -1]
            assert abs((box.x0 if heating else box.x1) - start[0]) <= box.width
            x = start[0] + (2 if heating else -2) * dpi / 72
            y = np.interp(x, *paths[i].vertices.T)
            link = Path([(x, np.clip(y, box.y0, box.y1)), (x, y)])
            if any(link.intersects_path(p, False) for j, p in enumerate(paths) if j != i):
                detached[i] = start
        assert set(detached) == {1, 5, 7, 8} and len(leaders) == len(detached)
        routes = []
        for i, start in detached.items():
            stem, = [h for h in leaders if h.get_color() == lines[i].color]
            route = stem.get_transform().transform_path(stem.get_path())
            assert np.linalg.norm(route.vertices[-1] - start) <= 3 * dpi / 72
            assert boxes[i].padded(2 * dpi / 72).contains(*route.vertices[0])
            assert np.linalg.norm(np.diff(route.vertices, axis=0), axis=1).sum() <= boxes[i].width
            assert all(ax.bbox.contains(*xy) for xy in route.vertices)
            assert not any(route.intersects_path(p, False) for p in paths + routes)
            assert not any(route.intersects_bbox(b.padded(stem.get_linewidth() * dpi / 144), False) for b in boxes)
            routes.append(route)


def test_budget_is_distinct_from_proven_impossibility(monkeypatch):
    from dscgen import direction_layout

    monkeypatch.setattr(direction_layout, "SEARCH_BUDGET", 1)
    first = Bbox.from_bounds(0, 0, 2, 2)
    second = Bbox.from_bounds(1, 0, 2, 2)
    third = Bbox.from_bounds(5, 0, 2, 2)
    with pytest.raises(PlotFailed, match="search budget"):
        _choose({"a": [(first, 0, 0)], "b": [(second, 0, 0), (third, 5, 0)]}, 0)


def test_projection_reserves_only_the_drawn_markers_and_preserves_breaks():
    import numpy as np
    from matplotlib.lines import Line2D

    from dscgen.direction_layout import _spans

    line = Line2D([0, 20, np.nan, 0, 20], [0, 0, np.nan, 20, 20], linewidth=2, marker="s",
                  markersize=8, markeredgewidth=2, markevery=[0])
    spans = _spans({line: (line.get_path(), 1)}, 72)
    assert spans(line, 10, 12, 3) == [(-4, 4), (16, 24)]
    assert (-8, 8) in spans(line, 4, 6, 3)


def test_same_colour_loop_leaders_avoid_other_traces_at_both_resolutions():
    from .test_mut_return_loop import cfg_with

    cfg = cfg_with(["cooling", "curve-count"]).set("cooling", scope=["per curve"]).set("curve-count", count=[2, 3])
    scene = make_plot(cfg, 7)
    lines = [line for c in scene.curves for line in c.lines]
    ax = lines[0].handle.axes
    fig = ax.figure
    FigureCanvasAgg(fig)
    leaders = [h for h in ax.lines if h not in [line.handle for line in lines]]
    assert len(leaders) == 2 and len(lines) == 6
    for dpi in (fig.dpi, scene.spec.dpi):
        fig.set_dpi(dpi)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        words = [text_box(line.direction_marks[0], renderer) for line in lines]
        for i, (line, box) in enumerate(zip(lines, words)):
            assert all(ax.bbox.contains(*corner) for corner in box.get_points())
            assert not any(box.padded(3 * dpi / 72).overlaps(b) for b in words[:i])
            for other in lines:
                stroke = other.handle.get_linewidth() * dpi / 144
                assert not drawn_path(other).intersects_bbox(box.padded(stroke + 3 * dpi / 72 - 1e-7), False)
        for h in leaders:
            path = h.get_transform().transform_path(h.get_path())
            assert all(ax.bbox.contains(*xy) for xy in path.vertices)
            assert not any(path.intersects_bbox(b.padded(h.get_linewidth() * dpi / 144), False) for b in words)
            # The two leaders point to the inner loop of the three overlapping red loops.
            for line in lines:
                if line.index != 1:
                    assert not path.intersects_path(drawn_path(line), filled=False)


def test_narrow_loop_word_keeps_three_points_around_every_painted_pixel():
    import numpy as np
    from matplotlib.backends.backend_agg import RendererAgg

    from .test_mut_return_loop import cfg_with

    cfg = cfg_with(["cooling", "curve-count"]).set("cooling", scope=["per curve"]).set("curve-count", count=[2, 3])
    scene = make_plot(cfg, 4)
    lines = [line for c in scene.curves for line in c.lines]
    assert len(lines) == 6 and all(len(line.direction_marks) == 1 for line in lines)
    word, = lines[0].direction_marks
    assert word.get_text() == "heating" and scene.texts.owner_detail(word) == (0, None, 0)
    fig = word.figure
    for dpi in (fig.dpi, scene.spec.dpi):
        fig.set_dpi(dpi)
        renderer = RendererAgg(*fig.bbox.size, dpi)
        word.draw(renderer)
        box = text_box(word, renderer)
        assert all(word.axes.bbox.contains(*xy) for xy in box.get_points())
        alpha = np.asarray(renderer.buffer_rgba())[:, :, 3]
        rows, cols = np.nonzero(alpha)
        assert len(rows)
        # Use Matplotlib's path intersection independently of the layout's stroke projections.
        for line in lines:
            path = drawn_path(line)
            gap = (3 + line.handle.get_linewidth() / 2) * dpi / 72
            for x in set(cols):
                y = alpha.shape[0] - rows[cols == x]
                strip = Bbox.from_extents(x, y.min() - 1, x + 1, y.max())
                assert not path.intersects_bbox(strip.padded(gap), False)


@pytest.mark.parametrize("item,gap", [("cooling", 6), ("direction-arrow", 4)])
def test_own_curve_also_clears_the_side_of_a_noisy_word(item, gap):
    import numpy as np
    from matplotlib.backends.backend_agg import RendererAgg

    if item == "cooling":
        cfg = load().only([item, "plot-title-visible"]).set("plot-title-visible", template="none")
    else:
        cfg = load().only([item]).set(item, kind="word", heating="heating")
    scene = make_plot(cfg.set("base", noise="high"), 21)
    line = scene.curves[0]
    word, = line.direction_marks
    assert word.get_text() == "heating"
    fig = word.figure
    for dpi in (fig.dpi, scene.spec.dpi):
        fig.set_dpi(dpi)
        renderer = RendererAgg(*fig.bbox.size, dpi)
        word.draw(renderer)
        rows, cols = np.nonzero(np.asarray(renderer.buffer_rgba())[::-1, :, 3] >= 128)
        path = drawn_path(line)
        # Check both the coloured ink and the full rectangle, including its lateral clearance.
        nearest = min(distance_to_path(np.array([x + 0.5, y + 0.5]), path) for x, y in zip(cols, rows))
        radius = line.handle.get_linewidth() / 2
        assert nearest * 72 / dpi - radius >= gap
        box = text_box(word, renderer)
        assert not path.intersects_bbox(box.padded((gap + radius) * dpi / 72 - 1e-6), False)


def test_automatic_legend_stays_in_its_corner_and_clear_of_the_words():
    from .test_mut_cooling import ALL

    scene = make_plot(load().only(ALL), 902)
    assert scene.spec.legend["loc"] == scene.layout["corner"] == "lower left"
    words = [word for c in scene.curves for word in c.direction_marks]
    assert len(words) == 4
    ax = words[0].axes
    fig = ax.figure
    FigureCanvasAgg(fig)
    for dpi in (fig.dpi, scene.spec.dpi):
        fig.set_dpi(dpi)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        legend = ax.get_legend()
        border = 1 + legend.get_frame().get_linewidth() * dpi / 144
        box = legend.get_window_extent(renderer).padded(border)
        assert all(ax.bbox.contains(*xy) for xy in box.get_points())
        assert box.x0 + box.x1 < ax.bbox.x0 + ax.bbox.x1
        assert box.y0 + box.y1 < ax.bbox.y0 + ax.bbox.y1
        assert not any(box.overlaps(text_box(word, renderer)) for word in words)


def test_direction_words_and_elbows_clear_other_labels_and_lines_at_both_resolutions():
    from .test_mut_result_block import ITEMS

    scene = make_plot(load().only(ITEMS + ["event-number", "curve-count"]), 317)
    lines = scene.curves
    words = [word for line in lines for word in line.direction_marks if word.get_text()]
    assert len(words) == len(lines) == 7
    ax = words[0].axes
    fig = ax.figure
    FigureCanvasAgg(fig)
    stems = [h for h in ax.lines if h not in [line.handle for line in lines]]
    assert stems
    for dpi in (fig.dpi, scene.spec.dpi):
        fig.set_dpi(dpi)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        fixed = [text_box(t, renderer) for group in ("event texts", "corner texts") for t in scene.texts.artists(group)]
        for line, word in zip(lines, words):
            assert scene.texts.owner_detail(word) == (line.index, None, 0)
            box = text_box(word, renderer)
            assert all(ax.bbox.contains(*xy) for xy in box.get_points())
            assert not any(box.padded(2 * dpi / 72 - 1e-6).overlaps(other) for other in fixed)
            fixed.append(box)
            for trace in lines:
                pad = (trace.handle.get_linewidth() / 2 + (4 if trace is line else 2)) * dpi / 72
                assert not drawn_path(trace).intersects_bbox(box.padded(pad - 1e-6), False)
        for i, stem in enumerate(stems):
            path = stem.get_transform().transform_path(stem.get_path())
            assert all(ax.bbox.contains(*xy) for xy in path.vertices)
            assert not any(path.intersects_bbox(b.padded(stem.get_linewidth() * dpi / 144), False) for b in fixed)
            assert not any(path.intersects_path(h.get_transform().transform_path(h.get_path()), False)
                           for h in stems[:i])
            owner, = [line for line in lines if line.color == stem.get_color()]
            assert distance_to_path(path.vertices[-1], drawn_path(owner)) <= 3 * dpi / 72
            assert not any(path.intersects_path(drawn_path(line), False) for line in lines if line is not owner)
