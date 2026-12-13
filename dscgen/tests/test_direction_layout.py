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
                                         (400002754, False), (400002755, False)])
def test_pilot86_rejects_occluded_words_without_changing_the_canvas(seed, ticks):
    cfg = (load().only(["cooling", "curve-count", "event-number"])
           .set("curve-count", count=13).set("event-number", count=[0, 8])
           .set("tick-direction", on=ticks))
    with pytest.raises(PlotFailed, match=r"panel 0: .*direction word"):
        make_plot(cfg, seed)
