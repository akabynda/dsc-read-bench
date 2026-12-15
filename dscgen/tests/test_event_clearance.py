"""Clear event glyphs and their backing against the actual ink at both resolutions."""
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
from matplotlib.figure import Figure

from dscgen.placement import SceneLayout
from dscgen.placement_events import place_events
from dscgen.texts import STACK_GAP_PT, Texts


@pytest.fixture
def drawing():
    fig = Figure(figsize=(4.005, 3.005), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((.1, .1, .8, .8), xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
    scene = SimpleNamespace(axes={"main": ax}, panel=1)
    scene.texts = Texts(scene)
    scene.texts.event_anchors = {0: 0}
    yield scene, fig, ax
    fig.clear()


def _label(scene, ax, sign=1, *, y=.5, event=0, word="235.5"):
    a = ax.annotate(word, (.5, y), xytext=(0, sign * 4), textcoords="offset points", fontsize=10,
                    ha="center", va="bottom" if sign > 0 else "top")
    return scene.texts.add("event texts", a, 0, event, 1)


def _ink(artist):
    fig = artist.figure
    renderer = RendererAgg(*fig.bbox.size, fig.dpi)
    artist.draw(renderer)
    return np.asarray(renderer.buffer_rgba())[:, :, 3] > 0


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("backed", [True, False])
def test_second_line_clears_a_wide_stroke_at_both_densities(drawing, sign, backed):
    scene, fig, ax = drawing
    label = _label(scene, ax, sign)
    unit = fig.dpi / 72 / ax.bbox.height
    line = ax.axhline(.5 + sign * 13 * unit, lw=16)
    assert (_ink(label) & _ink(line)).any()
    if backed:
        label.set_bbox({"boxstyle": "square,pad=0", "facecolor": (1, 1, 1, .4), "edgecolor": "none"})
    layout = SceneLayout([scene], fig, 137)
    place_events(layout)
    dy = sign * label.xyann[1] - 4
    step = label.get_fontsize() + STACK_GAP_PT
    assert step < dy <= 2 * step
    assert label.xy == (.5, .5) and label.xyann[0] == 0
    assert scene.texts.owner_detail(label) == (0, 0, 1)
    assert scene.texts._event_shifts == {label: pytest.approx(sign * dy)}
    for dpi in layout.densities:
        with layout.at(dpi):
            assert not (_ink(label) & _ink(line)).any()
    if backed:
        assert label.get_bbox_patch().get_facecolor() == (1, 1, 1, .4)


def test_backing_alone_does_not_move_the_label(drawing):
    scene, fig, ax = drawing
    label = _label(scene, ax, word="I       I")
    line = ax.axvline(.5, lw=1, ymax=.57)
    assert not (_ink(line) & _ink(label)).any()
    label.set_bbox({"boxstyle": "square,pad=0", "facecolor": "white", "edgecolor": "none"})
    assert (_ink(line) & _ink(label)).any()
    place_events(SceneLayout([scene], fig, 137))
    assert label.xyann == (0, 4) and not scene.texts._event_shifts


def test_second_line_beyond_a_nearer_anchor_is_unavailable(drawing):
    scene, fig, ax = drawing
    label = _label(scene, ax)
    unit = fig.dpi / 72 / ax.bbox.height
    line = ax.axhline(.5 + 13 * unit, lw=16)
    other = _label(scene, ax, y=.5 + 34 * unit, event=1)
    assert (_ink(label) & _ink(line)).any()
    place_events(SceneLayout([scene], fig, 137))
    assert label.xyann == other.xyann == (0, 4)
    assert not scene.texts._event_shifts
