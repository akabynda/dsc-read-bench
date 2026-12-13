"""Event annotations in dense panels, on return branches and next to a magnified fragment."""
from collections import Counter

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from dscgen import PlotFailed, load, make_plot
from dscgen.draw import event_plot_points
from dscgen.texts import STACK_GAP_PT, text_box

KEYS = ("event-temperature", "event-heat", "event-word", "event-letter")


def settings(curves, events, *keys):
    return (load().only(["curve-count", "event-number", *keys])
            .set("curve-count", count=curves).set("event-number", count=events))


def check_labels(scene):
    labels = scene.texts.artists("event texts")
    expected = Counter((c.index, ev.index, line.branch, ev.info[k]["text"][0])
                       for c in scene.curves for line in c.lines for ev in line.drawn_events
                       for k in KEYS if k in ev.info)
    assert Counter((*scene.texts.owner_detail(a), a.get_text()) for a in labels) == expected
    fig = labels[0].figure
    FigureCanvasAgg(fig)
    old = fig.dpi
    try:
        for dpi in (old, scene.panels[0].spec.dpi):
            fig.set_dpi(dpi)
            renderer = fig.canvas.get_renderer()
            boxes, last = [], {}
            for a in labels:
                owner = scene.texts.owner_detail(a)
                ci, ei, branch = owner
                line = scene.curves[ci].lines[branch]
                ev = next(e for e in line.drawn_events if e.index == ei)
                point = event_plot_points(scene, line, ev)["tg" if ev.is_step else "peak"]
                assert a.axes is line.handle.axes and a.xy == point
                box, frame = text_box(a, renderer), a.axes.bbox
                assert frame.x0 <= box.x0 < box.x1 <= frame.x1 and frame.y0 <= box.y0 < box.y1 <= frame.y1
                anchor = a.axes.transData.transform(point)[1]
                if a.get_va() == "bottom":
                    assert box.y0 > last.get(owner, anchor)
                    last[owner] = box.y1
                else:
                    assert box.y1 < last.get(owner, anchor)
                    last[owner] = box.y0
                for other in boxes:
                    if box.x0 < other.x1 and box.x1 > other.x0:
                        assert max(box.y0 - other.y1, other.y0 - box.y1) >= STACK_GAP_PT * dpi / 72 - 1e-6
                boxes.append(box)
            for curve in scene.curves:
                for line in curve.lines:
                    for word in line.direction_marks:
                        assert not any(text_box(word, renderer).overlaps(box) for box in boxes)
    finally:
        fig.set_dpi(old)
    return len(labels)


@pytest.mark.parametrize("curves,keys,events,labels,size", [
    (8, ("panels", *KEYS[:2]), 57, 68, (1350, 1200)),
    (4, ("return-loop", KEYS[0]), 22, 22, (1350, 600)),
])
def test_dense_annotations_retain_owners_and_canvas(curves, keys, events, labels, size):
    cfg = settings(curves, [0, 8], *keys)
    s = make_plot(cfg, 400011136)
    assert s.image.size == size
    assert sum(len(l.drawn_events) for p in s.panels for c in p.curves for l in c.lines) == events
    assert sum(check_labels(p) for p in s.panels) == labels
    assert s.output == make_plot(cfg, 400011136).output


def test_sixteen_direction_words_cannot_fit_among_sixty_event_labels():
    with pytest.raises(PlotFailed, match="panel 0: heating direction word cannot fit near curve 0, branch 0"):
        make_plot(settings(8, [0, 8], "return-loop", KEYS[0]), 400011136)


def test_infeasible_column_of_vertical_words_is_rejected():
    with pytest.raises(PlotFailed, match="panel 1: .*54 labels"):
        make_plot(settings(15, [0, 8], "panels", "event-word"), 400004736)


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("seed", [5, 15])
def test_refit_at_fragment_scale(key, seed):
    zoom = "zoom-fragment"
    s = make_plot(settings(2, 2, key, zoom), seed)
    assert sum(len(c.drawn_events) for c in s.curves) == 4
    assert check_labels(s)
    values = s.runs[zoom].values
    assert values["margins"][0] == pytest.approx(s.spec.limits["y"].margins)
    assert values["side"] == ["above" if seed == 5 and key in KEYS[1:3] else "below"]
    ax = s.curves[0].handle.axes
    inset, = ax.child_axes
    scale = lambda a: a.transData.get_matrix().diagonal()[:2]  # noqa: E731
    np.testing.assert_allclose(scale(inset) / scale(ax), [1, values["magnification"][0]])
    assert ax.bbox.y0 < inset.bbox.y0 < inset.bbox.y1 < ax.bbox.y1
    renderer = ax.figure.canvas.get_renderer()
    assert not any(text_box(a, renderer).overlaps(inset.bbox) for a in s.texts.artists("event texts"))
