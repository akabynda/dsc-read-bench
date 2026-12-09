"""Item 110, panel-letter; and items 53, 66, 93, 107 and 110 on together with event-number and curve-count."""
import contextlib
import io
import re
import string

import numpy as np
import pytest
from PIL import Image

from dscgen import MUTATORS, ConfigError, PlotFailed, load, make_plot
from dscgen.labels import covered_points
from dscgen.mutator import Mutator

from .helpers import ink

KEY = "panel-letter"
FORM = {"a": r"[a-z]", "(a)": r"\([a-z]\)", "a)": r"[a-z]\)", "A": r"[A-Z]"}


def keep(scene, m):
    """After the layout: the letter's box and the boxes it is placed by, in pixels (y up)."""
    def read(scene, fig, axes):
        r = fig.canvas.get_renderer()
        main = axes["main"]
        main.get_tightbbox(r)  # labels and title placed as drawn
        text = scene.runs[KEY].values["text"][0]
        (letter,) = [a for g in ("corner texts", "other") for a in scene.texts.artists(g) if a.get_text() == text]
        box = lambda a: tuple(float(v) for v in a.get_window_extent(r).extents)  # noqa: E731
        scene.info.update(letter=box(letter), frame=box(main), ylabel=box(main.yaxis.label),
                          xlabel=box(main.xaxis.label), title=box(main.title), figure=(fig.bbox.width, fig.bbox.height),
                          weight=letter.get_fontweight(), size=letter.get_fontsize())
    scene.on("draw_final", read)


PROBE = Mutator(9110, "t110-keep", "draw", {}, keep)


@contextlib.contextmanager
def probe():
    cfg = load()
    MUTATORS[PROBE.key] = PROBE
    try:
        yield cfg.update({"mutators": {PROBE.key: {"on": False, "p": 1}}})
    finally:
        MUTATORS.pop(PROBE.key, None)


def test_forms_and_places_of_one_letter():
    seen = set()
    with probe() as cfg:
        cfg = cfg.only([KEY, PROBE.key])
        for seed in range(24):
            s = make_plot(cfg, seed)
            v = s.runs[KEY].values
            (form,), (place,), (text,) = v["form"], v["place"], v["text"]
            assert re.fullmatch(FORM[form], text)
            i = s.info
            x0, y0, x1, y1 = i["letter"]
            fx0, fy0, fx1, fy1 = i["frame"]
            assert 0 <= x0 and x1 <= i["figure"][0] and 0 <= y0 and y1 <= i["figure"][1]  # inside the image
            if place == "inside upper left":
                assert fx0 < x0 < x1 < (fx0 + fx1) / 2 and (fy0 + fy1) / 2 < y0 < y1 < fy1
            elif place == "outside upper left":
                assert x0 == pytest.approx(i["ylabel"][0], abs=0.5) and y1 == pytest.approx(i["title"][3], abs=0.5)
                assert x1 < fx0  # left of the frame
            else:
                assert y1 < i["xlabel"][1] and (x0 + x1) / 2 == pytest.approx((fx0 + fx1) / 2, abs=0.5)
            assert i["weight"] == "bold" and i["size"] == 12
            seen.add((form, place))
    assert len({f for f, _ in seen}) == 4 and len({p for _, p in seen}) == 3


def test_letters_differ_within_a_figure():
    cfg = load().only([KEY, "panels"]).set("panels", rows=[2, 2], cols=[2, 3])
    letters = set()
    for seed in range(5):
        s = make_plot(cfg, seed)
        texts = [p.runs[KEY].values["text"][0] for p in s.panels]
        assert len(set(texts)) == len(texts) == len(s.panels)  # a different letter on every panel
        assert len({p.runs[KEY].values["form"][0] for p in s.panels}) == 1  # one form and place for the figure
        assert len({p.runs[KEY].values["place"][0] for p in s.panels}) == 1
        letters.update(t.strip("()").lower() for t in texts)
    assert len(letters) > 10 and letters <= set(string.ascii_lowercase)


def test_a_figure_with_more_panels_than_letters_is_skipped():
    with pytest.raises(PlotFailed, match="letters for 26 panels"):
        make_plot(load().only([KEY, "panels"]).set("panels", rows=[1, 1], cols=[27, 27]), 0)


def test_limits():
    load().set(KEY, form=["(a)"], place=["under the plot"])
    for name, bad in (("form", ["[a]"]), ("place", ["right"]), ("form", [])):
        with pytest.raises(ConfigError):
            load().set(KEY, **{name: bad})


ALL = ["right-scale", "axis-text-color", "strips", "panels", "panel-letter", "event-number", "curve-count"]


def test_items_53_66_93_107_110_together():
    cfg = load().only(ALL).set("base", noise="low").set("event-number", count=[1, 3]).set("curve-count", count=[1, 6])
    cfg = cfg.set("strips", p=0.5)  # panels with strips and panels with a right scale
    made = tops = 0
    on = set()
    for seed in range(12):
        try:
            s = make_plot(cfg, seed)
        except PlotFailed:
            continue
        made += 1
        a = ink(Image.open(io.BytesIO(s.output)))
        for p in s.panels:
            start, end = p.points.get("span", (0, len(p.points["xy"])))
            pts = dict(zip(p.points["names"], s.image.xy[start:end]))
            hidden = covered_points(p)
            for corner in ("box_tl", "box_tr", "box_br", "box_bl"):  # the frame where the main box says
                x, y = pts[(corner,)]
                assert a[int(y) - 1:int(y) + 2, int(x) - 1:int(x) + 2].max() > 0.6, (seed, p.panel, corner)
            for c in p.curves:  # each curve on a registered axes: its strip, the right scale or the main axes
                assert c.axes_name in p.geometry["axes"]
                on.add(c.axes_name.split()[0])
            for name, (x, y) in pts.items():
                if name[0] in ("peak", "tg") and not hidden[name]:  # a point under a legend or text may miss
                    c, r = int(np.floor(x)), int(np.floor(y))
                    assert a[r - 2:r + 3, c - 2:c + 3].max() > 0.5, (seed, p.panel, name)
                    tops += 1
        texts = [p.runs["panel-letter"].values["text"][0] for p in s.panels]
        assert len(set(texts)) == len(texts)
    assert made >= 10 and tops >= 20 and on == {"main", "right", "strip"}
