"""Item 120, mass-text."""
import contextlib

import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from dscgen import MUTATORS, ConfigError, load, make_plot
from dscgen.mutator import Mutator
from dscgen.texts import CORNERS, text_in_corner

from .helpers import with_test_mutators

MUT = "mass-text"
FORMS = {"{m} mg": "{} mg", "m = {m} mg": "m = {} mg", "Sample mass: {m} mg": "Sample mass: {} mg"}


def renderer_of(artist):
    """A renderer for an artist of a closed figure (pyplot leaves it a canvas that cannot draw)."""
    fig = artist.figure
    if not hasattr(fig.canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    return fig.canvas.get_renderer()


def test_the_masses_in_a_free_corner():
    with with_test_mutators() as cfg:
        cfg = cfg.only([MUT, "test-curves"]).set("test-curves", k=[1, 3])
        forms, legends = set(), 0
        for seed in range(12):
            s = make_plot(cfg, seed)
            (t,) = s.texts.artists("corner texts")
            v = s.runs[MUT].values
            masses = ", ".join(str(c.mass_mg) for c in s.curves)
            assert t.get_text() == FORMS[v["form"][0]].format(masses) == v["text"][0]
            assert s.texts.owner(t) == ((0, None) if len(s.curves) == 1 else (None, None))
            corner = v["corner"][0]
            assert corner in s.spec.corners_taken
            if s.layout.get("legend"):
                legends += 1
                assert corner != s.layout["corner"]
            r = renderer_of(t)
            box, frame = t.get_window_extent(r), t.axes.get_window_extent(r)
            assert frame.x0 < box.x0 and box.x1 < frame.x1 and frame.y0 < box.y0 and box.y1 < frame.y1
            upper, left = corner.startswith("upper"), corner.endswith("left")
            assert (box.y1 > frame.y1 - 0.2 * frame.height) if upper else (box.y0 < frame.y0 + 0.2 * frame.height)
            assert (box.x0 < frame.x0 + 0.05 * frame.width) if left else (box.x1 > frame.x1 - 0.05 * frame.width)
            forms.add(v["form"][0])
        assert forms == set(FORMS) and legends


def test_a_decimal_comma():
    with with_test_mutators() as cfg:
        cfg = cfg.only([MUT, "test-curves", "test-numbers"]).set("test-curves", k=[2, 2]).set(MUT, form=["{m} mg"])
        s = make_plot(cfg, 3)
        (t,) = s.texts.artists("corner texts")
        assert t.get_text() == "; ".join(str(c.mass_mg).replace(".", ",") for c in s.curves) + " mg"


def _fill(scene, m):
    """A text in every corner, placed before item 120's."""
    scene.on("draw_curves", lambda scene, fig, axes: [text_in_corner(scene, f"taken {c}", c) for c in CORNERS])


FILL = Mutator(9302, "test-fill-corners", "draw", {}, _fill, order=119.5)


@contextlib.contextmanager
def with_fill(cfg):
    MUTATORS[FILL.key] = FILL
    try:
        yield cfg.update({"mutators": {FILL.key: {"on": True, "p": 1}}})
    finally:
        MUTATORS.pop(FILL.key)


def test_with_every_corner_taken_it_stacks_in_one():
    with with_fill(load().only([MUT])) as cfg:
        corners = set()
        for seed in range(8):
            s = make_plot(cfg, seed)
            corner = s.runs[MUT].values["corner"][0]
            texts = {t.get_text(): t for t in s.texts.artists("corner texts")}
            first, mine = texts[f"taken {corner}"], texts[s.runs[MUT].values["text"][0]]
            r = renderer_of(mine)
            a, b = first.get_window_extent(r), mine.get_window_extent(r)
            assert (b.y1 <= a.y0 + 1e-6) if corner.startswith("upper") else (b.y0 >= a.y1 - 1e-6)
            corners.add(corner)
        assert len(corners) >= 3


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        load().set(MUT, form=["{m}mg"])
