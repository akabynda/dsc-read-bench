"""Event annotations in dense panels, on return branches and next to a magnified fragment."""
from collections import Counter

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from dscgen import PlotFailed, load, make_plot
from dscgen.draw import event_plot_points
from dscgen.event_layout import _alternatives, _vertical_order
from dscgen.labels import record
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


def test_sixteen_direction_words_cannot_fit_among_sixty_event_labels(monkeypatch):
    from dscgen import direction_layout
    from dscgen.mutators import return_loop

    original, options = return_loop.fit_words, direction_layout._options
    counts, tried = [], {}

    def observe(scene, fig, words, gap, slides):
        counts.append((len(words), len(scene.texts.artists("event texts")), gap))
        return original(scene, fig, words, gap, slides)

    def candidates(line, word, *args):
        key = (line.index, line.branch)
        tried[key] = False
        for choice in options(line, word, *args):
            tried[key] = True
            yield choice

    monkeypatch.setattr(return_loop, "fit_words", observe)
    monkeypatch.setattr(direction_layout, "_options", candidates)
    with pytest.raises(PlotFailed, match="panel 0: heating direction word cannot fit near curve 3, branch 0"):
        make_plot(settings(8, [0, 8], "return-loop", KEYS[0]), 400011136)
    assert counts == [(16, 60, 3)]
    assert tried == {(c, b): True for c in range(3) for b in (0, 1)} | {(3, 0): False}


def test_infeasible_column_of_vertical_words_is_rejected():
    cfg = settings(15, [0, 8], "panels", "event-word")
    fixed = cfg.set("event-word", rotation="vertical", melting="melting", step="glass transition",
                    crystallization="Tc")
    with pytest.raises(PlotFailed, match="panel 1: .*54 labels"):
        make_plot(fixed, 400004736)


def test_allowed_spelling_keeps_every_event_and_records_the_effective_choice_per_panel():
    s = make_plot(settings(15, [0, 8], "panels", "event-word"), 400004736)
    assert [check_labels(panel) for panel in s.panels] == [14, 54]
    data = record(s, "sample.png")
    assert data["mutators"]["event-word"]["step"] == ["glass transition"]
    panel, = data["panels"]
    run = panel["mutators"]["event-word"]
    assert run["events"] == ["all"] and run["step"] == ["Tg"] and run["rotation"] == ["vertical"]
    assert run["layout_changes"] == [{"parameter": "step", "drawn": "glass transition", "effective": "Tg"}]
    steps = [e for c in panel["curves"] for e in c["events"] if e["drawn"] and e["type"] == "glass_transition"]
    assert steps and all(e["info"]["event-word"]["text"] == ["Tg"] for e in steps)


def test_equal_offsets_in_a_downward_stack_preserve_the_owner_order():
    def try_stack(y):
        return _vertical_order(np.full(3, y), np.full(3, 3.0), np.zeros(3, bool), (0, 0, 12, 12), 1,
                               [[0, 1, 2]] * 3, [[], [], []], [(0, 0, 0)] * 3, budget=12)

    assert try_stack(1) is None
    np.testing.assert_allclose(try_stack(8), [0, -4, -8])


def test_strip_size_is_shared_before_render_and_the_alternate_rotation_keeps_the_anchors():
    cfg = settings(7, [0, 8], "strips", "font-size", "event-word", "event-arrow")
    scene = make_plot(cfg, 400010149)
    assert check_labels(scene) == 7
    size = scene.runs["font-size"].values["size"][-1]
    assert {a.get_fontsize() for a in scene.texts.artists("event texts")} == {size}
    rule, = [c for c in scene.rules.record()["constraints"] if c["owner"] == "font-size"]
    assert 6 <= size <= rule["effective"][1] < 16
    assert scene.runs["event-word"].values["rotation"] == ["horizontal"]
    with pytest.raises(PlotFailed, match="event text"):
        make_plot(cfg.set("font-size", size=16), 400010149)


def test_one_shared_strip_font_across_panels():
    cfg = (settings(5, 1, "panels", "strips", "font-size", "event-letter")
           .set("strips", scales="own scales").set("panels", rows=2, cols=1))
    scene = make_plot(cfg, 0)
    assert [check_labels(panel) for panel in scene.panels] == [5, 5]
    assert scene.runs["font-size"].values == scene.panels[1].runs["font-size"].values


def test_alternate_symbol_keeps_italics_and_the_arrow_offset():
    cfg = (settings(1, 1, "event-word", "italic", "event-arrow")
           .set("base", event="melting").set("event-word", rotation="horizontal")
           .set("italic", groups=["symbols"]).set("event-arrow", side="top"))
    scene = make_plot(cfg, 3)
    word, = scene.texts.artists("event texts")
    offset = word.xyann
    assert {word.get_text() for _ in _alternatives(scene)} == {"melting", r"$\mathit{Tm}$"}
    assert word.xyann == offset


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
