"""Item 122, sample-name."""
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from dscgen import MUTATORS, ConfigError, load, make_plot
from dscgen.mutator import Mutator

from .helpers import with_test_mutators

MUT = "sample-name"
WORDS = ["PET", "stearic acid", "indium"]


def cfg_with(cfg=None, more=(), **values):
    cfg = load() if cfg is None else cfg
    return cfg.only([MUT, *more]).set(MUT, **values).update({"words": {"substances": WORDS}})


def renderer_of(artist):
    """A renderer for an artist of a closed figure (pyplot leaves it a canvas that cannot draw)."""
    fig = artist.figure
    if not hasattr(fig.canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    return fig.canvas.get_renderer()


def test_a_word_of_the_list_in_a_free_corner_framed_or_not():
    with with_test_mutators() as cfg:
        cfg = cfg_with(cfg, ["test-curves"], place=["corner inside"]).set("test-curves", k=[1, 3])
        names, frames = set(), set()
        for seed in range(10):
            s = make_plot(cfg, seed)
            (t,) = s.texts.artists("corner texts")
            v = s.runs[MUT].values
            assert t.get_text() == v["name"][0] and t.get_text() in WORDS
            assert s.texts.owner(t) == ((0, None) if len(s.curves) == 1 else (None, None))
            assert v["corner"][0] in s.spec.corners_taken and v["corner"][0] != s.layout.get("corner")
            patch = t.get_bbox_patch()
            if v["frame"][0] == "yes":
                assert patch.get_edgecolor() == (0, 0, 0, 1) and patch.get_facecolor()[3] == 0
            else:
                assert patch is None
            names.add(t.get_text())
            frames.add(v["frame"][0])
        assert names == set(WORDS) and frames == {"yes", "no"}


def _long_title(scene, m):
    scene.spec.title.override = "Differential scanning calorimetry of the samples as received, second run"


LONG_TITLE = Mutator(9303, "test-long-title", "layout", {}, _long_title)


def outside(cfg, seed):
    s = make_plot(cfg, seed)
    (t,) = [t for t in s.texts.artists("other") if t.get_text() in WORDS]
    r = renderer_of(t)
    return s, t, t.get_window_extent(r), t.axes.get_window_extent(r), t.axes.title.get_window_extent(r)


def test_over_the_axes_on_the_title_line_or_over_the_title():
    for seed in range(4):
        s, t, box, frame, title = outside(cfg_with(place=["outside top"]), seed)
        assert s.runs[MUT].values["line"] == ["title line"] and t is t.axes._left_title
        assert box.y0 > frame.y1 and box.x0 >= frame.x0 - 1e-6 and box.x1 < title.x0  # left of the title
        assert box.y0 < title.y1 and title.y0 < box.y1  # on its line
        assert s.texts.owner(t) == (0, None) and t.get_text() in WORDS
    cfg = cfg_with(place=["outside top"], frame=["yes"])
    MUTATORS[LONG_TITLE.key] = LONG_TITLE
    try:
        cfg = cfg.update({"mutators": {LONG_TITLE.key: {"on": True, "p": 1}}})
        for seed in range(3):
            s, t, box, frame, title = outside(cfg, seed)
            assert s.runs[MUT].values["line"] == ["over the title"]
            lift = (2 + 3) * t.figure.dpi / 72  # 2 points over the title, past the frame's 3-point pad
            assert box.y0 >= title.y1 + lift - 1e-6 and box.x0 == pytest.approx(frame.x0)
    finally:
        MUTATORS.pop(LONG_TITLE.key)
    with with_test_mutators() as cfg:  # the exo note over the y axis: the name goes over the title
        cfg = cfg_with(cfg, ["test-exo"], place=["outside top"]).set("test-exo", variant=["above"])
        s, t, box, frame, title = outside(cfg, 1)
        (note,) = [n.get_window_extent(renderer_of(n)) for n in s.texts.artists("other") if n is not t]
        assert s.runs[MUT].values["line"] == ["over the title"] and box.y0 >= title.y1 and box.y0 > note.y1


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        load().set(MUT, place=["outside bottom"])
    with pytest.raises(ConfigError):
        load().set(MUT, frame=[True])
