"""Item 27, cooling; and the four mutators of items 23, 24, 26 and 27 together."""
import contextlib
import csv
import io
import json

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_hex, to_rgb
from PIL import Image

from dscgen import MUTATORS, ConfigError, PlotFailed, direction_layout, generate, load, make_plot
from dscgen.draw import fraction_to_pixels
from dscgen.mutator import Mutator
from dscgen.mutators import cooling

from .helpers import with_test_mutators
from .test_points import check_scene


def cfg_with(direction=("heating", "cooling"), scope=("one for all", "per curve"), more=()):
    return load().only(["cooling", *more]).set("cooling", direction=list(direction), scope=list(scope))


def _texts(scene, m):
    """Every text drawn on the axes, after tight_layout, in scene.info: text, position, color, box in image pixels."""
    def grab(scene, fig, axes):
        renderer, dpi = fig.canvas.get_renderer(), scene.spec.dpi
        size = tuple(int(v + 1e-8) for v in fig.get_size_inches() * dpi)
        scene.info["texts"] = []
        for t in (t for ax in axes.values() for t in ax.texts):
            frac = fig.transFigure.inverted().transform(t.get_window_extent(renderer).get_points())
            (x0, y0), (x1, y1) = fraction_to_pixels(frac, fig, dpi, size)
            scene.info["texts"].append((t.get_text(), *map(float, t.get_position()), to_hex(t.get_color()),
                                        (x0, y1, x1, y0)))
        legend = axes["main"].get_legend()
        if legend is not None:
            frac = fig.transFigure.inverted().transform(legend.get_window_extent(renderer).get_points())
            (x0, y0), (x1, y1) = fraction_to_pixels(frac, fig, dpi, size)
            scene.info["legend_box"] = (x0, y1, x1, y0)
    scene.on("draw_labels", lambda scene, fig, axes: scene.on("draw_final", grab))


def _recolor(scene, m):
    """The texts in magenta, after test-texts has read them, so the curves' own colour in the image is only theirs."""
    scene.on("draw_final", lambda scene, fig, axes: [t.set_color("#ff00ff") for ax in axes.values() for t in ax.texts])


def _hide_direction_marks(scene, m):
    """Hide registered marks after layout, keeping the geometry for a comparison of the words' pixels."""
    def hide(scene, fig, axes):
        for c in scene.curves:
            for artist in c.direction_marks:
                artist.set_visible(False)
    scene.on("draw_labels", lambda scene, fig, axes: scene.on("draw_final", hide))


def _no_direction_in_title(scene, m):
    scene.spec.title.override = "DSC of the sample"


def _lean(scene, m):
    """A heating-frame shape that is not symmetric about the top: each peak leans to the right."""
    def drawn(scene, curve, ev, j):
        if not ev.is_step:
            old = ev.shape
            ev.wrap_shape(lambda T, e: old(T, e) * (1 + 0.5 * np.tanh((T - e.center) / e.p["width_K"])))
    scene.on("event_drawn", drawn)


def _wrap(scene, m):
    """A wrapper that is not symmetric about the top, on every event: the profile grows to the right."""
    def drawn(scene, curve, ev, j):
        ev.wrappers.append(lambda T, y, e: y * (1 + 0.3 * np.tanh((T - e.center) / e.p["width_K"])))
    scene.on("event_drawn", drawn)


LOCAL = [Mutator(9201, "test-texts", "draw", {}, _texts),
         Mutator(9202, "test-title", "layout", {}, _no_direction_in_title),
         Mutator(9203, "test-lean", "events", {}, _lean),
         Mutator(9204, "test-recolor", "draw", {}, _recolor),
         Mutator(9205, "test-wrap", "events", {}, _wrap),
         Mutator(9206, "test-hide-direction-marks", "draw", {}, _hide_direction_marks)]


@contextlib.contextmanager
def local(cfg, on=("test-texts", "test-title", "test-lean")):
    """The test mutators registered, those named on."""
    saved = {m.key: MUTATORS.get(m.key) for m in LOCAL}
    for m in LOCAL:
        MUTATORS[m.key] = m
    try:
        yield cfg.update({"mutators": {m.key: {"on": m.key in on, "p": 1} for m in LOCAL}})
    finally:
        for key, m in saved.items():
            if m is None:
                MUTATORS.pop(key, None)
            else:
                MUTATORS[key] = m


def pair(cfg, seed):
    """The plot with cooling on, and the same plot recorded on heating."""
    return make_plot(cfg, seed), make_plot(cfg.set("cooling", on=False), seed)


def test_peaks_are_mirrored_crystallizations_with_the_onset_on_the_hot_side():
    cfg = cfg_with(["cooling"]).set("base", event=["melting", "crystallization"])
    skewed = 0
    for seed in range(10):
        s, h = pair(cfg, seed)
        (c,), (c0,) = s.curves, h.curves
        (ev,), (ev0,) = c.events, c0.events
        assert c.direction == "cooling" and ev.kind == "crystallization" and ev.direction == "exo" and ev.sign == 1
        assert ev.center == ev0.center
        T = c.fine
        assert np.array_equal(ev.profile(T), ev0.height * ev0.unit_shape(2 * ev0.center - T))  # +h P(2c - T)
        t, t0 = ev.truth, ev0.truth
        assert t["peak_C"] == pytest.approx(t0["peak_C"], abs=0.011) and t["onset_C"] > t["peak_C"]
        assert t["onset_C"] == pytest.approx(2 * t0["peak_C"] - t0["onset_C"], abs=0.03)  # the mirrored leading edge
        assert t["dH"] == pytest.approx(t0["dH"], rel=1e-4)  # the same shape sampled at mirrored points
        assert ev.reach(100, 0.02) == pytest.approx(ev0.reach(100, 0.02)[::-1], abs=1e-12)
        skewed += ev.p["skew"] > 0
    assert skewed


def test_steps_go_the_other_way_at_the_same_place():
    cfg = cfg_with(["cooling"]).set("base", event="glass_transition")
    for seed in range(6):
        s, h = pair(cfg, seed)
        (c,), (c0,) = s.curves, h.curves
        (ev,), (ev0,) = c.events, c0.events
        assert ev.kind == "glass_transition" and np.array_equal(ev.profile(c.fine), -ev0.profile(c0.fine))
        assert ev.truth["tg_C"] == pytest.approx(ev0.truth["tg_C"], abs=0.011)
        assert np.allclose(c.clean - c.baseline_at(c.T), -(c0.clean - c0.baseline_at(c0.T)), rtol=0, atol=1e-12)
        assert np.array_equal(c.noise_values, c0.noise_values)


def test_shapes_of_other_items_are_mirrored_last():
    with local(cfg_with(["cooling"]).set("base", event="melting")) as cfg:
        for seed in range(3):
            s, h = pair(cfg, seed)
            (ev,), (ev0,) = s.curves[0].events, h.curves[0].events  # both lean right in the heating frame
            T = s.curves[0].fine
            assert np.array_equal(ev.profile(T), ev0.height * ev0.unit_shape(2 * ev0.center - T))


def test_wrappers_are_mirrored_with_the_shape():
    """With a wrapper of another item the whole heating profile is mirrored (a peak, pointing up) or turned (a step)."""
    with local(cfg_with(["cooling"]), on=["test-wrap"]) as cfg:  # one event, in the same place on heating
        kinds = set()
        for seed in range(8):
            s, h = pair(cfg, seed)
            for ev, ev0 in zip(s.curves[0].events, h.curves[0].events):
                assert ev.wrappers == [] and len(ev0.wrappers) == 1 and ev.center == ev0.center
                T = s.curves[0].fine
                if ev.is_step:
                    assert ev.profile(T) == pytest.approx(-ev0.profile(T), rel=1e-12, abs=1e-15)
                else:
                    assert ev.sign == 1 and ev.kind == "crystallization"
                    assert ev.profile(T) == pytest.approx(ev0.profile(2 * ev0.center - T) / ev0.sign, rel=1e-12,
                                                          abs=1e-15)
                    assert ev.truth["onset_C"] > ev.truth["peak_C"]
                assert ev.reach(100, 0.02) == pytest.approx(ev0.reach(100, 0.02)[::-1] if not ev.is_step else
                                                            ev0.reach(100, 0.02), abs=0.06)  # measured, 0.05 K
                kinds.add(ev.is_step)
        assert kinds == {True, False}


def test_the_title_names_the_direction():
    s = make_plot(cfg_with(["cooling"]), 2)
    assert s.title_text == f"Sample mass {s.mass_mg} mg, cooling rate 10 K/min"
    assert "heating rate" in make_plot(cfg_with(["heating"]), 2).title_text
    mixed = cfg_with(scope=["per curve"], more=["curve-count"]).set("curve-count", count=[3, 3])
    words = set()
    for seed in range(8):
        s = make_plot(mixed, seed)
        directions = [c.direction for c in s.curves]
        assert directions == s.runs["cooling"].values["direction"]
        word = "heating/cooling" if len(set(directions)) > 1 else directions[0]
        assert f"{word} rate" in s.title_text.replace("\n", " ")
        words.add(word)
    assert words >= {"heating/cooling"} and len(words) > 1


def test_curves_are_marked_when_the_title_does_not_tell():
    with local(cfg_with(scope=["per curve"], more=["curve-count"]).set("curve-count", count=[2, 3])) as cfg:
        marked = unmarked = 0
        for seed in range(10):
            s = make_plot(cfg.set("test-title", on=False), seed)
            mixed = len({c.direction for c in s.curves}) > 1
            words = s.info["texts"]
            if not mixed:
                assert words == [] and all("cooling" not in c.info for c in s.curves)
                unmarked += 1
                continue
            marked += 1
            assert len(words) == len(s.curves)
            for c, (text, x, y, color, _) in zip(s.curves, words):
                start = 0 if c.direction == "heating" else -1
                assert text == c.direction and color == c.color and x == c.x[start]
                assert y >= c.y[start] and y in c.y  # at the start, raised to a point of the line under it
                assert c.info["cooling"]["mark"] == ["word"]
        assert marked and unmarked
        for seed in range(3):  # one curve and a title without the direction: the curve is marked
            s = make_plot(cfg.set("curve-count", on=False), seed)
            ((text, x, *_),) = s.info["texts"]
            c = s.curves[0]
            assert text == c.direction and x == (c.x[0] if c.direction == "heating" else c.x[-1])


def test_registered_marks_are_drawn_and_item_84_takes_ownership():
    """Registered cooling words account for the ink in their boxes; real item 84 supplies its own registered words
    without a second mark from cooling."""
    with local(cfg_with(scope=["per curve"], more=["curve-count"]).set("curve-count", count=[2, 2])) as cfg:
        for seed in range(3):
            s = make_plot(cfg, seed)
            hidden = make_plot(cfg.set("test-hide-direction-marks", on=True), seed)
            other = make_plot(cfg.set("direction-arrow", on=True, kind="word", heating="Heating", cooling="Cooling"),
                              seed)
            for picture in (s, other):
                words = picture.texts.artists("other")
                assert len(words) == len(picture.curves) == 2
                for c in picture.curves:
                    (word,) = c.direction_marks
                    assert word in words and word.axes is c.handle.axes
                    assert picture.texts.owner(word) == (c.index, None)
                    if picture is s:
                        assert word.get_text() == c.direction and c.info["cooling"]["mark"] == ["word"]
                    else:
                        assert word.get_text() == c.direction.capitalize()
                        assert c.info["direction-arrow"]["word"] == [word.get_text()]
                        assert "mark" not in c.info.get("cooling", {})
            assert all(not word.get_visible() for c in hidden.curves for word in c.direction_marks)
            a, b = (np.asarray(Image.open(io.BytesIO(x.output)).convert("RGB"), int) for x in (s, hidden))
            rows, cols = np.nonzero(np.abs(a - b).sum(axis=2))
            inside = np.zeros(rows.size, bool)
            for *_, (x0, y0, x1, y1) in s.info["texts"]:
                inside |= (cols >= x0 - 1) & (cols <= x1 + 1) & (rows >= y0 - 1) & (rows <= y1 + 1)
            assert len(s.info["texts"]) == 2 and rows.size > 50 and inside.all()


@pytest.mark.parametrize("panels", [False, True])
def test_audit_words_fit_final_frames_and_clear_their_curves(panels):
    cfg = (cfg_with(scope=["per curve"], more=["curve-count", "plot-title-visible"])
           .set("base", noise="high", baseline="flat", event="crystallization",
                convention="exo_down", units="K_Wg", style="plain")
           .set("curve-count", count=[3, 3]).set("plot-title-visible", template="none"))
    if panels:
        cfg = cfg.set("panels", on=True, rows=[1, 1], cols=[2, 2])
    s = make_plot(cfg, 360004)
    for panel in s.panels or [s]:
        fig = panel.curves[0].handle.figure
        FigureCanvasAgg(fig)
        renderer = fig.canvas.get_renderer()
        for c in panel.curves:
            (word,) = c.direction_marks
            assert word in panel.texts.artists("other")
            assert panel.texts.owner(word) == (c.index, None)
            box = word.get_window_extent(renderer)
            frame = word.axes.get_window_extent(renderer)
            assert frame.x0 <= box.x0 < box.x1 <= frame.x1
            assert frame.y0 <= box.y0 < box.y1 <= frame.y1
            path = c.handle.get_transform().transform_path(c.handle.get_path())
            stroke = c.handle.get_linewidth() * fig.dpi / 144
            assert not path.intersects_bbox(box.padded(stroke), filled=False)


def own_colour_in_words(s, tolerance=40):
    """Per direction word: the pixels inside its box, and inside the axes 6 px from their edges, within `tolerance` of
    its curve's colour in every channel (the words themselves are magenta). Words whose curve shares its colour with
    another curve, or whose box meets the legend, are left out."""
    a = np.asarray(Image.open(io.BytesIO(s.output)).convert("RGB"), int)
    pts = dict(zip(s.points["names"], s.image.xy))
    (left, top), (right, bottom) = pts[("box_tl",)] + 6, pts[("box_br",)] - 6
    legend = s.info.get("legend_box")
    counts = []
    for c, (*_, (x0, y0, x1, y1)) in zip(s.curves, s.info["texts"]):
        rgb = np.array(to_rgb(c.color)) * 255
        if any(np.abs(np.array(to_rgb(o.color)) * 255 - rgb).max() <= tolerance for o in s.curves if o is not c):
            continue
        if legend is not None and x0 < legend[2] and legend[0] < x1 and y0 < legend[3] and legend[1] < y1:
            continue
        r0, r1 = int(max(y0, top)), int(min(y1, bottom))
        c0, c1 = int(max(x0, left)), int(min(x1, right))
        box = a[r0:r1 + 1, c0:c1 + 1]
        counts.append(int((np.abs(box - rgb).max(axis=2) <= tolerance).sum()))
    return counts


def test_words_stand_clear_of_their_noisy_curves():
    """The word sits above the highest point of its line under it: its curve's colour does not enter its box. (At its
    start point, above the noise of that point only, the curve entered 27 of these 31 boxes.)"""
    cfg = cfg_with(scope=["per curve"], more=["curve-count"]).set("base", noise="high").set("curve-count", count=[1, 2])
    with local(cfg, on=["test-texts", "test-title", "test-recolor"]) as cfg:
        counts = []
        for seed in range(40):
            s = make_plot(cfg, seed)
            assert len(s.info["texts"]) == len(s.curves)
            counts += own_colour_in_words(s)
        assert len(counts) == 31 and counts == [0] * len(counts)


def test_labels(tmp_path):
    cfg = cfg_with(scope=["per curve"], more=["curve-count", "event-number"]).set("event-number", count=[1, 3])
    out = generate(cfg, 10, 800, tmp_path / "set")
    rows = list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))
    records = {rec["seed"]: rec for rec in map(json.loads, open(out / "plots.jsonl", encoding="utf-8"))}
    cooled = 0
    for r in rows:
        c = records[int(r["seed"])]["curves"][int(r["curve"])]
        assert r["direction"] == c["direction"]
        if r["direction"] == "cooling" and r["event"] != "glass_transition":
            cooled += 1
            assert r["event"] == "crystallization" and float(r["onset_C"]) > float(r["peak_C"])
        elif r["direction"] == "heating" and r["event"] != "glass_transition":
            assert float(r["onset_C"]) < float(r["peak_C"])
    assert cooled > 3


def test_points_on_the_drawn_line():
    cfg = cfg_with(["cooling"], ["one for all"], ["event-number"]).set("base", noise="low") \
        .set("event-number", count=[1, 4])
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(8)) >= 8


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        cfg_with(["up"])
    with pytest.raises(ConfigError, match="not among the options"):
        cfg_with(scope=["all"])


def test_other_draws_stay():
    with with_test_mutators() as cfg:
        for seed in range(5):
            a = make_plot(cfg.only(["test-float"]), seed)
            b = make_plot(cfg.only(["test-float", "cooling"]), seed)
            assert a.runs["test-float"].values == b.runs["test-float"].values
            assert a.knobs == b.knobs and a.mass_mg == b.mass_mg and a.window.mid == b.window.mid


ALL = ["range-width", "range-place", "scan-rate", "cooling", "event-number", "curve-count"]


def fits_direction_words(groups):
    """Exhaustively check rectangle conflicts without using the layout solver."""
    boxes = list(set().union(*groups))
    blocked = [{i for i, (x, y, r, t) in enumerate(boxes) if x <= right and r >= left and y <= top and t >= bottom}
               for left, bottom, right, top in boxes]

    def fits(remaining):
        if not remaining:
            return True
        first, *rest = sorted(remaining, key=len)
        others = set().union(*rest)
        # Replacing a position by one that blocks fewer of the same boxes always preserves a fit.
        conflicts = [blocked[i] & others for i in first]
        tried = []
        for conflict in sorted(conflicts, key=len):
            if any(previous <= conflict for previous in tried):
                continue
            tried.append(conflict)
            free = [group - conflict for group in rest]
            if all(free) and fits(free):
                return True
        return False

    return fits([{i for i, b in enumerate(boxes) if b in group} for group in groups])


def test_dense_series_reaches_direction_words_and_exhausts_positions(monkeypatch):
    """Count failures before word fitting separately. Observe the actual fit and its unmodified candidates."""
    cfg = load().only(ALL)
    reached, rejected, exhausted = set(), set(), {}
    options, fit = direction_layout._options, cooling.fit_words

    def observe_positions(line, word, *args, **kwargs):
        boxes = set()
        for option in options(line, word, *args, **kwargs):
            boxes.add(tuple(option[0].extents))
            yield option
        exhausted[word] = boxes  # only when the real iterator is exhausted

    def observe_fit(scene, fig, words, gap_pt):
        reached.add(scene.seed)
        exhausted.clear()
        try:
            return fit(scene, fig, words, gap_pt)
        except PlotFailed as error:
            if "cannot fit near curve" in str(error):
                line, = [line for line, word in words if exhausted.get(word) == set()]
                assert str(error) == (f"panel 0: {line.direction} direction word cannot fit near curve "
                                      f"{line.index}, branch {line.branch} in the final frame with a {gap_pt:g} pt gap")
            else:
                assert str(error) == f"panel 0: cannot fit all {len(words)} direction words without overlap"
                assert all(exhausted.get(word) for _, word in words)
                assert not fits_direction_words([exhausted[word] for _, word in words])
            rejected.add(scene.seed)
            raise

    monkeypatch.setattr(direction_layout, "_options", observe_positions)
    monkeypatch.setattr(cooling, "fit_words", observe_fit)
    seeds = range(900, 930)
    for seed in seeds:
        try:
            make_plot(cfg, seed)
        except PlotFailed:
            assert seed not in reached or seed in rejected
        else:
            assert seed in reached
    assert len(set(seeds) - reached) <= 2


@pytest.mark.parametrize("dense", [True, False])
def test_items_23_24_26_27_together(tmp_path, dense):
    cfg = load().only(ALL)
    if not dense:
        cfg = cfg.set("curve-count", count=[1, 3])
    out = generate(cfg, 30, 900, tmp_path / "set")
    rows = list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))
    records = list(map(json.loads, open(out / "plots.jsonl", encoding="utf-8")))
    failed = list(csv.DictReader(open(out / "failed.csv", encoding="utf-8")))
    assert not failed
    assert [r["seed"] for r in records] == list(range(900, 930))
    assert all((out / r["path"]).is_file() and isinstance(r["layout_warnings"], list) for r in records)
    assert [(int(r["seed"]), r["path"], int(r["curve"]), int(r["event_number"]), r["layout_warning"])
            for r in rows] == [(r["seed"], r["path"], c["index"], j, "1" if r["layout_warnings"] else "0")
                               for r in records for c in r["curves"] for j in range(c["n_events"])]
    issues = [(r["seed"], w["panel"], w["reason"]) for r in records
              for w in r["layout_warnings"] if w["code"] == "direction-fit"]
    if dense:
        # A detached word needs a clear leader. Distinguish an exhausted individual domain from
        # exhaustion of combinations when each word has at least one unobstructed candidate.
        no_place = {905: 1, 908: 1, 911: 11}
        no_joint_fit = {910, 912, 918, 925, 929}
        expected = {s: f"panel 0: cooling direction word cannot fit near curve {i}, branch 0 "
                       "in the final frame with a 6 pt gap" for s, i in no_place.items()}
        expected.update({r["seed"]: f"panel 0: cannot fit all {r['n_curves']} direction words without overlap"
                         for r in records if r["seed"] in no_joint_fit})
        assert issues == [(s, 0, expected[s]) for s in sorted(expected)]
        for r in records:
            if r["seed"] in expected:
                assert len(r["curves"]) == r["n_curves"]
                assert all(c["info"]["cooling"]["mark"] == ["word"] for c in r["curves"])
    else:
        assert len(issues) <= 2
    for rec in records:
        w = rec["window"]
        assert w["width_K"] == rec["mutators"]["range-width"]["width"][0] and w["start_C"] > -273
        assert w["mid_C"] == rec["mutators"]["range-place"]["middle"][0]
        rates = [c["rate_K_per_min"] for c in rec["curves"]]
        directions = sorted({c["direction"] for c in rec["curves"]})
        title = rec["title"].replace("\n", " ")
        shown = ", ".join(f"{r:g}" for r in rates) if len(set(rates)) > 1 else f"{rates[0]:g}"
        assert f"{'/'.join(directions[::-1]) if len(directions) > 1 else directions[0]} rate {shown} K/min" in title
    for r in rows:
        if r["event"] != "glass_transition":
            assert (float(r["onset_C"]) > float(r["peak_C"])) == (r["direction"] == "cooling")
    low = cfg.set("base", noise="low").set("curve-count", count=[1, 3]).set("event-number", count=[1, 4])
    assert sum(check_scene(make_plot(low, seed)) for seed in range(6)) >= 6
