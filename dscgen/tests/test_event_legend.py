"""A final placement of an automatic legend must preserve the event labels it frees."""
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox

from dscgen import PlotFailed, direction_layout, event_layout, readability
from dscgen.mutators import direction_arrow, name_place
from dscgen.texts import Texts, text_box


@pytest.fixture
def conflict():
    fig = Figure(figsize=(5, 3), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((.1, .1, .8, .8))
    ax.plot([0, 1], [0, 1], label="Sample A")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    key = ax.legend(loc="upper right")
    scene = SimpleNamespace(axes={"main": ax}, curves=[], panel=0, applied_keys=[], runs={},
                            spec=SimpleNamespace(legend={"loc": "upper right"}, dpi=150))
    scene.panels = [scene]
    scene.texts = Texts(scene)
    label = ax.annotate("Tm", xy=(.86, .89), xytext=(0, 4), textcoords="offset points", va="bottom", ha="center")
    scene.texts.add("event texts", label, curve=2, event=1, branch=1)
    return scene, fig, key, label


def test_only_failed_panel_moves_automatic_key(conflict, monkeypatch):
    s, fig, key, a = conflict
    assert event_layout.fit_formats(s, fig, event_layout.fixed_boxes(s, fig)) == (1, 1)
    monkeypatch.setattr(event_layout, "_vertical_order", lambda *args: pytest.fail("another full search"))
    event_layout.fit_final(s, fig, s.axes)
    assert s.texts.event_legend is key and s.spec.legend["loc"] == "upper right"
    assert (a.xy, a.xyann, a.get_text(), s.texts.owner_detail(a)) == ((.86, .89), (0, 4), "Tm", (2, 1, 1))
    assert fig.dpi == 100
    for dpi in (100, 150):
        fig.set_dpi(dpi)
        rd = fig.canvas.get_renderer()
        box = key.get_window_extent(rd).padded(1 + key.get_frame().get_linewidth() * dpi / 144)
        text, frame = text_box(a, rd), a.axes.bbox
        assert frame.contains(*box.p0) and frame.contains(*box.p1)
        assert box.x0 + box.x1 > frame.x0 + frame.x1 and box.y0 + box.y1 > frame.y0 + frame.y1
        assert not box.padded(4 * dpi / 72 - 1e-6).overlaps(text)
        assert not box.fully_overlaps(Bbox.union([text, Bbox.from_bounds(*a.axes.transData.transform(a.xy), 0, 0)]))


def test_keep_existing_success(conflict, monkeypatch):
    s, fig, key, a = conflict
    a.xy = (.3, .4)
    monkeypatch.setattr(event_layout, "_retry_legend", lambda *args: pytest.fail("unexpected retry"))
    event_layout.fit_final(s, fig, s.axes)
    assert key.get_bbox_to_anchor() is a.axes.bbox


def test_trial_must_also_fit_at_export_density(conflict, monkeypatch):
    s, fig, key, a = conflict
    measure = key.get_window_extent
    checked = []

    def moved_box(renderer):
        if key.get_bbox_to_anchor() is not a.axes.bbox:
            checked.append(fig.dpi)
            if fig.dpi == s.spec.dpi:
                return text_box(a, renderer)
        return measure(renderer)

    monkeypatch.setattr(key, "get_window_extent", moved_box)
    with pytest.raises(PlotFailed, match="1 allowed formats"):
        event_layout.fit_final(s, fig, s.axes)
    assert checked == [100, 150, 100, 150]
    assert key.get_bbox_to_anchor() is a.axes.bbox and fig.dpi == 100


@pytest.mark.parametrize("reason", ["legend-place", "extra axes", "inset", "custom anchor"])
def test_reject_fixed_or_multiple_axes(conflict, reason):
    s, fig, key, a = conflict
    if reason == "legend-place":
        s.applied_keys.append(reason)
    elif reason == "extra axes":
        s.axes["right"] = a.axes.twinx()
    elif reason == "inset":
        a.axes.inset_axes((.1, .1, .2, .2))
    else:
        key.set_bbox_to_anchor((0, 0, 1, 1))
    anchor = key.get_bbox_to_anchor()
    with pytest.raises(PlotFailed, match="1 allowed formats"):
        event_layout.fit_final(s, fig, s.axes)
    assert key.get_bbox_to_anchor() is anchor


@pytest.mark.parametrize("dy", [-37, -66])
def test_reject_key_between_text_and_anchor(conflict, monkeypatch, dy):
    s, fig, key, a = conflict
    a.xy, a.xyann = (.86, .65), (0, 45)
    # Both shifts clear the text by 4 pt but cover its path or the labelled point itself.
    monkeypatch.setattr(event_layout, "_slide", lambda *args: (0, dy))
    with pytest.raises(PlotFailed, match="1 allowed formats"):
        event_layout.fit_final(s, fig, s.axes)
    assert key.get_bbox_to_anchor() is a.axes.bbox


@pytest.mark.parametrize("offset", [(50, 0), (0, 20)])
@pytest.mark.parametrize("style", ["->", "-"])
def test_reserve_event_arrows(conflict, monkeypatch, offset, style):
    s, fig, key, a = conflict
    arrow = a.axes.annotate("", xy=(.8, .74), xytext=offset, textcoords="offset points",
                            arrowprops={"arrowstyle": style, "shrinkA": 0, "shrinkB": 2})
    s.texts.own(arrow, 0, 2)
    fig.canvas.draw()
    before = bytes(fig.canvas.buffer_rgba())
    extent = arrow.arrow_patch.get_window_extent().extents.copy()
    monkeypatch.setattr(event_layout, "_slide", lambda *args: (0, -37))
    with pytest.raises(PlotFailed, match="1 allowed formats"):
        event_layout.fit_final(s, fig, s.axes)
    assert key.get_bbox_to_anchor() is a.axes.bbox
    np.testing.assert_array_equal(arrow.arrow_patch.get_window_extent().extents, extent)
    fig.canvas.draw()
    assert bytes(fig.canvas.buffer_rgba()) == before
    arrow.set_visible(False)
    event_layout.fit_final(s, fig, s.axes)
    assert s.texts.event_legend is key


@pytest.mark.parametrize("offset", [(-24, 0), (0, -24)])
@pytest.mark.parametrize("style", ["->", "-"])
def test_undrawn_event_arrow_matches_rendered_clearance(conflict, offset, style):
    s, fig, key, a = conflict
    ax = a.axes
    arrow = ax.annotate("", xy=(.89, .8), xytext=offset, textcoords="offset points",
                        arrowprops={"arrowstyle": style, "lw": 1, "shrinkA": 0, "shrinkB": 2})
    s.texts.own(arrow, 0, 1)
    original = arrow.xy, arrow.xyann, a.xy, a.xyann
    measured = {}
    for dpi in (100, 150):
        fig.set_dpi(dpi)
        measured[dpi], = event_layout._arrow_boxes(s, ax, fig.canvas.get_renderer())
    fig.set_dpi(100)
    event_layout.fit_final(s, fig, s.axes)
    assert s.texts.event_legend is key and original == (arrow.xy, arrow.xyann, a.xy, a.xyann)
    for dpi, predicted in measured.items():
        fig.set_dpi(dpi)
        fig.canvas.draw()
        rd = fig.canvas.get_renderer()
        box = key.get_window_extent(rd).padded(1 + key.get_frame().get_linewidth() * dpi / 144)
        span = arrow.get_window_extent(rd)
        span.update_from_data_xy([ax.transData.transform(arrow.xy)], ignore=False)
        span = span.padded(1 + arrow.arrow_patch.get_linewidth() * dpi / 144)
        np.testing.assert_allclose(predicted.extents, span.extents, atol=1e-8, rtol=0)
        assert not box.padded(4 * dpi / 72 - 1e-6).overlaps(span)


@pytest.mark.parametrize("predraw", [False, True])
def test_heading_and_letter_sample_move_with_key(conflict, predraw):
    s, fig, _, a = conflict
    ax = a.axes
    line, = ax.lines
    s.line_handles = [line]
    s.spec.lines = [SimpleNamespace(curve=2)]
    key = ax.legend(loc="upper right", title="Samples", handler_map={line: name_place.LetterHandler(s, {2: "A"})})
    s.texts.add("curve names", key.get_title())
    other = s.texts.add("curve names", ax.text(.2, .3, "outside"))
    if predraw:
        fig.canvas.draw()
    event_layout.fit_final(s, fig, s.axes)
    assert s.texts.event_legend is key
    # Later direction words see only the ordinary name, event label and whole key at each dpi.
    _, obstacles, legends = direction_layout._measure(s, fig, [], s.spec.dpi)
    assert len(legends) == 2 and len(obstacles) == 6
    assert any(box.overlaps(text_box(other, fig.canvas.get_renderer())) for box in obstacles)
    for dpi in (100, 150):
        fig.set_dpi(dpi)
        fig.canvas.draw()
        rd = fig.canvas.get_renderer()
        box = key.get_window_extent(rd)
        for child in (key.get_title(), *key.legend_handles):
            part = child.get_window_extent(rd)
            assert box.contains(*part.p0) and box.contains(*part.p1)
        assert not box.overlaps(text_box(a, rd))


@pytest.fixture(params=["head on curve", "arrow beside"])
def direction(conflict, request):
    s, fig, key, a = conflict
    ax = a.axes
    x, y = np.linspace(0, 1, 101), np.full(101, .8)
    ax.lines[0].set_data(x, y)
    s.spec.limits = {"y": SimpleNamespace(inverted=False)}
    line = SimpleNamespace(x=x, y=y, y_clean=y, handle=ax.lines[0], direction="heating", axes_name="main",
                           color="red", direction_marks=[])
    s.curves = [SimpleNamespace(lines=[line])]
    arrow = (direction_arrow.head_on_curve(ax, line, .91) if request.param == "head on curve"
             else direction_arrow.arrow_beside(s, ax, line, .91))
    arrow.arrow_patch.set_linewidth(3)
    direction_arrow.register_direction_mark(s, line, arrow)
    return arrow


def test_moved_legend_clears_direction_arrow(conflict, direction):
    s, fig, key, a = conflict
    arrow = direction
    original = arrow.xy, arrow.xyann, a.xy, a.xyann
    event_layout.fit_final(s, fig, s.axes)
    assert s.texts.event_legend is key and original == (arrow.xy, arrow.xyann, a.xy, a.xyann)
    expected = list(event_layout._direction_boxes(s, fig))
    for dpi, measured in zip((100, 150), expected, strict=True):
        fig.set_dpi(dpi)
        fig.canvas.draw()
        rd = fig.canvas.get_renderer()
        box = key.get_window_extent(rd).padded(1 + key.get_frame().get_linewidth() * dpi / 144)
        transform = arrow.axes.transData if arrow.xycoords == "data" else arrow.xycoords
        span = arrow.get_window_extent(rd)
        span.update_from_data_xy([transform.transform(arrow.xy)], ignore=False)
        span = span.padded(1 + arrow.arrow_patch.get_linewidth() * dpi / 144)
        np.testing.assert_allclose(measured.extents, span.extents * (100 / dpi), atol=1e-8, rtol=0)
        assert not box.padded(4 * dpi / 72 - 1e-6).overlaps(span)


def test_rejected_slide_preserves_rendered_arrow(conflict, direction, monkeypatch):
    s, fig, key, a = conflict
    fig.canvas.draw()
    before = bytes(fig.canvas.buffer_rgba())
    extent = direction.arrow_patch.get_window_extent().extents.copy()
    monkeypatch.setattr(event_layout, "_slide", lambda *args: (0, -37))
    with pytest.raises(PlotFailed, match="1 allowed formats"):
        event_layout.fit_final(s, fig, s.axes)
    assert key.get_bbox_to_anchor() is a.axes.bbox and fig.dpi == 100
    np.testing.assert_array_equal(direction.arrow_patch.get_window_extent().extents, extent)
    fig.canvas.draw()
    assert bytes(fig.canvas.buffer_rgba()) == before


@pytest.mark.parametrize("parameter,values", [("rotation", ["horizontal", "vertical"]), ("melting", ["Tm", "melting"])])
def test_failed_trial_restores_original_labels_and_transform(conflict, monkeypatch, parameter, values):
    s, fig, key, a = conflict
    a.xy, a.xyann = (.86, .84), (0, 8)
    s.texts._event_shifts[a] = 4
    run = SimpleNamespace(settings={parameter: values}, values={parameter: values[:1]})
    ev = SimpleNamespace(info={"event-word": {"text": ["Tm"]}})
    s.texts.event_options = [(run, parameter, [(a, ev)])]
    tried = []

    def reject(*args):
        assert key.get_bbox_to_anchor() is not a.axes.bbox
        tried.append((a.xyann, a.get_rotation(), a.get_text()))
        return False

    monkeypatch.setattr(event_layout, "_legend_fits", reject)
    with pytest.raises(PlotFailed, match="2 allowed formats"):
        event_layout.fit_final(s, fig, s.axes)
    alternate = ((0, 4), 90, "Tm") if parameter == "rotation" else ((0, 4), 0, "melting")
    assert tried == [((0, 4), 0, "Tm")] * 2 + [alternate] * 2
    assert key.get_bbox_to_anchor() is a.axes.bbox and not hasattr(s.texts, "event_legend")
    assert a.xyann == (0, 8) and a.get_rotation() == 0 and a.get_text() == "Tm"
    assert s.texts._event_shifts == {a: 4} and run.values == {parameter: values[:1]}
    assert ev.info["event-word"]["text"] == ["Tm"]
    fig.set_dpi(150)
    assert key.get_bbox_to_anchor() is a.axes.bbox


def test_later_stages_keep_only_this_legend_in_place(conflict, monkeypatch):
    s, fig, key, a = conflict
    event_layout.fit_final(s, fig, s.axes)
    rd = fig.canvas.get_renderer()
    block = [key.get_window_extent(rd)]
    pair = [readability._Mark(0, "main", artist, artist.get_window_extent(rd)) for artist in (key, a)]
    monkeypatch.setattr(readability, "_slide", lambda *args: (-1, 0))
    monkeypatch.setattr(direction_layout, "_options", lambda *args: [(block[0],)])
    monkeypatch.setattr(direction_layout, "_slide", lambda *args: (-1, 0))
    for allowed in (False, True):
        assert direction_layout._free_start(s, fig, None, a, [], [], block, block, 0, 0, []) is allowed
        key.get_window_extent(rd)  # As in the intervening measurement of all readability marks.
        assert readability._move_corner([s], pair, pair, set(), rd) is allowed
        s.texts.event_legend = object()


@pytest.mark.parametrize("densities", [(100, 150), (150, 100)])
def test_ink_adjustment_keeps_clearance_to_own_moved_legend(conflict, densities):
    s, fig, key, a = conflict
    ax = a.axes
    a.xy = (.86, .5)
    s.texts.event_anchors = {a: a.xy}
    rd = fig.canvas.get_renderer()
    edge = key.get_window_extent(rd).y0 - 1 - key.get_frame().get_linewidth() * fig.dpi / 144
    dy = text_box(a, rd).y1 + 4 * fig.dpi / 72 - edge
    key.set_bbox_to_anchor(ax.bbox.translated(0, dy).transformed(ax.transAxes.inverted()).bounds)
    checks = {}
    for dpi in densities:
        fig.set_dpi(dpi)
        rd = fig.canvas.get_renderer()
        checks[dpi] = [readability._Mark(0, "main", obj, obj.get_window_extent(rd)) for obj in (key, a)]
    mark = checks[fig.dpi][1]
    row = mark.bounds[1] + next(i for i, pixels in enumerate(mark.masks[0]) if pixels.max() >= 128)
    ax.lines[0].set_ydata([ax.transData.inverted().transform((0, row + .5))[1]] * 2)
    other = SimpleNamespace(panel=1, axes={}, texts=SimpleNamespace(event_legend=key))
    moves = readability._event_moves([s, other], fig, checks)
    shift = moves[a][2]
    assert shift > 0
    gap = (checks[100][0].box.y0 - 1 - checks[100][1].box.y1) * 72 / 100 - key.get_frame().get_linewidth() / 2
    assert gap == pytest.approx(4) and gap - shift < 4
    s.texts.event_legend = key
    assert not readability._event_moves([s], fig, checks)
