"""Real cooling, return-loop, direction-arrow and signal-strength mutators together."""
import numpy as np
import pytest

from dscgen import MUTATORS, load, make_plot
from dscgen import pipeline
from dscgen.labels import columns, rows

from .helpers import reference


def loop_config():
    return (load().only(["return-loop", "cooling", "direction-arrow", "signal-strength", "curve-count",
                         "event-number"])
            .set("base", event="melting", noise="low", units="K_Wg")
            .set("curve-count", count=2).set("event-number", count=2)
            .set("cooling", scope="per curve")
            .set("return-loop", gap=2, shift=0.2, length=0.1, start="open")
            .set("direction-arrow", kind="word", heating="Heating", cooling="Cooling")
            .set("signal-strength", factor=2.5))


@pytest.fixture
def stacked(monkeypatch):
    """Select the core's stacked rule without replacing its calculation or any real mutator."""
    prepare, execute = pipeline.STAGE_CORE["layout"]

    def choose(scene):
        prepare(scene)
        if len(scene.curves) > 1:
            scene.layout["drawn_layout"] = "stacked"
    monkeypatch.setitem(pipeline.STAGE_CORE, "layout", (choose, execute))


@pytest.fixture
def text_owners(monkeypatch):
    """Keep the Curve objects passed to the public registration API, including each branch."""
    from dscgen.texts import Texts
    owners = {}
    add = Texts.add

    def capture(self, group, artist, curve=None, event=None):
        owners[artist] = curve
        return add(self, group, artist, curve=curve, event=event)
    monkeypatch.setattr(Texts, "add", capture)
    return owners


@pytest.mark.parametrize("direction", ["heating", "cooling"])
def test_stacked_loops_use_the_full_range_of_both_lines(stacked, direction, tmp_path):
    scene = make_plot(loop_config().set("cooling", direction=direction), 7)
    (tmp_path / "loop.png").write_bytes(scene.output)
    ranges = [(min(np.nanmin(line.noisy) for line in c.lines),
               max(np.nanmax(line.noisy) for line in c.lines)) for c in scene.curves]
    widest = max(high - low for low, high in ranges)
    for c, (low, high), level in zip(scene.curves, ranges, scene.layout["levels"]):
        assert c.shift == -(high + low) / 2 + level * 1.05 * widest
        assert all(line.y_map is c.y_map for line in c.lines)
    plotted = sorted((min(np.nanmin(line.y) for line in c.lines),
                      max(np.nanmax(line.y) for line in c.lines)) for c in scene.curves)
    assert all(high < next_low for (_, high), (next_low, _) in zip(plotted, plotted[1:]))


def test_without_branches_the_placement_keeps_its_exact_floats(stacked):
    scene = make_plot(load().only(["curve-count"]).set("curve-count", count=3), 7)
    widest = max(np.nanmax(c.noisy) - np.nanmin(c.noisy) for c in scene.curves)
    for c, level in zip(scene.curves, scene.layout["levels"]):
        assert not c.branches
        assert c.shift == -(np.nanmax(c.noisy) + np.nanmin(c.noisy)) / 2 + level * 1.05 * widest


@pytest.mark.parametrize("seed", [1001, 1002, 1003])
def test_all_off_keeps_the_benchmark_bytes_and_rows(tmp_path, seed):
    path = tmp_path / "reference.png"
    expected, _ = reference(seed, path)
    scene = make_plot(load(), seed)
    assert scene.output == path.read_bytes()
    (row,) = rows(scene, "plot.png", columns(MUTATORS))
    assert {key: row[key] for key in expected} == expected
    assert not scene.curves[0].branches


@pytest.mark.parametrize("factor", [0.25, 4])
@pytest.mark.parametrize("direction", ["heating", "cooling"])
@pytest.mark.parametrize("event", ["melting", "glass_transition"])
def test_signal_scales_each_branch_enthalpy_once_and_keeps_temperatures(factor, direction, event):
    cfg = (loop_config().set("signal-strength", factor=factor)
           .set("cooling", direction=direction).set("base", event=event))
    base = make_plot(cfg.set("signal-strength", on=False), 7)
    scaled = make_plot(cfg, 7)
    before, after = (rows(s, "plot.png", columns(MUTATORS)) for s in (base, scaled))
    assert len(before) == len(after) == 8
    assert {(r["curve"], r["branch"], r["event_number"]) for r in after} == {
        (c, b, e) for c in range(2) for b in range(2) for e in range(2)}
    for original, changed in zip(base.curves, scaled.curves):
        for line0, line in zip(original.lines, changed.lines):
            np.testing.assert_array_equal(line.x, line0.x)
            np.testing.assert_array_equal(line.noisy, line0.noisy)
            np.testing.assert_array_equal(line.y, factor * line0.y)
            np.testing.assert_array_equal(line.y_clean, factor * line0.y_clean)
            for ev0, ev in zip(line0.drawn_events, line.drawn_events):
                for key in ("onset_C", "peak_C", "tg_C"):
                    assert ev.truth[key] == ev0.truth[key]
                if ev.is_step:
                    assert ev.truth["dH"] is None
                else:
                    # Independent area / scan rate, in J/g, then one multiplication by Ω.
                    expected = np.trapezoid(np.abs(ev.profile(line.fine)), line.fine) / (line.rate_K_per_min / 60)
                    assert ev.truth["dH"] == pytest.approx(factor * expected, rel=1e-12)
                    assert ev.truth["dH"] == factor * ev0.truth["dH"]
                    assert (ev.truth["onset_C"] > ev.truth["peak_C"]) == (line.direction == "cooling")
    for r0, r1 in zip(before, after):
        for key in ("curve", "branch", "event_number", "direction", "event", "onset_C", "peak_C", "tg_C",
                    "T_start_C", "xlim0", "xlim1"):
            assert r1[key] == r0[key]
        for key in ("event_y", "ylim0", "ylim1"):
            assert r1[key] == pytest.approx(factor * r0[key], rel=1e-12)
        assert r1["dH"] == (None if r0["dH"] is None else factor * r0["dH"])


@pytest.mark.parametrize("kind", ["word", "arrow beside", "head on curve", "word and arrow beside"])
def test_real_116_marks_each_line_once_with_36_37_and_8(kind, text_owners, tmp_path):
    scene = make_plot(loop_config().set("direction-arrow", kind=kind), 7)
    (tmp_path / "marks.png").write_bytes(scene.output)
    lines = [line for c in scene.curves for line in c.lines]
    words = scene.texts.artists("other")
    with_word = kind in ("word", "word and arrow beside")
    with_arrow = kind != "word"
    assert len(words) == (len(lines) if with_word else 0)
    marks = [artist for line in lines for artist in line.direction_marks]
    assert len(marks) == len({id(artist) for artist in marks})
    assert len(marks) == len(lines) * (int(with_word) + int(with_arrow))
    for line in lines:
        assert "mark" not in line.info.get("cooling", {})
        assert "mark" not in line.info.get("return-loop", {})
        for artist in line.direction_marks:
            assert artist in line.handle.axes.texts
            if artist.get_text():
                assert artist in words
                assert text_owners[artist] is line
                assert artist.get_text() == {"heating": "Heating", "cooling": "Cooling"}[line.direction]
                assert scene.texts.owner(artist)[0] == line.index
            else:
                assert artist.arrow_patch is not None
                assert (artist.xy[0] > artist.xyann[0]) == (line.direction == "heating")


@pytest.mark.parametrize("on", [False, True])
def test_37_owns_both_fallback_words_when_116_is_off_or_skipped(on, text_owners, tmp_path):
    scene = make_plot(loop_config().set("direction-arrow", on=on, p=0), 7)
    (tmp_path / "fallback.png").write_bytes(scene.output)
    lines = [line for c in scene.curves for line in c.lines]
    words = scene.texts.artists("other")
    assert len(words) == len(lines) == 4
    for line in lines:
        (artist,) = line.direction_marks
        assert artist in words and artist.get_text() == line.direction
        assert text_owners[artist] is line
        assert line.info["return-loop"]["mark"] == ["word"]
        assert "mark" not in line.info.get("cooling", {})
        assert scene.texts.owner(artist)[0] == line.index


def test_36_registers_its_words_with_the_curve_owner(text_owners):
    cfg = (load().only(["cooling", "curve-count", "plot-title-visible"])
           .set("cooling", scope="per curve").set("curve-count", count=2)
           .set("plot-title-visible", template="none"))
    scene = make_plot(cfg, 7)
    assert len(scene.texts.artists("other")) == 2
    for line in scene.curves:
        (word,) = line.direction_marks
        assert word in scene.texts.artists("other") and text_owners[word] is line
        assert word.get_text() == line.direction
        assert line.info["cooling"]["mark"] == ["word"]


@pytest.mark.parametrize("marking", ["cooling", "return-loop", "direction-arrow"])
def test_each_mutator_keeps_a_registered_mark_on_only_that_line(monkeypatch, marking):
    from dscgen.marks import register_direction_mark
    prepare, execute = pipeline.STAGE_CORE["layout"]

    def prepare_mark(scene):
        execute(scene)

        def place(scene, fig, axes):
            line = scene.curves[0].lines[-1]
            word = axes[line.axes_name].text(line.x[0], line.y[0], "prior mark")
            register_direction_mark(scene, line, word)
        scene.on("draw_curves", place)
    monkeypatch.setitem(pipeline.STAGE_CORE, "layout", (prepare, prepare_mark))
    cfg = loop_config().set("direction-arrow", on=marking == "direction-arrow")
    if marking == "cooling":
        cfg = cfg.set("return-loop", on=False).set("plot-title-visible", on=True, template="none")
    scene = make_plot(cfg, 7)
    marked = scene.curves[0].lines[-1]
    for line in (line for c in scene.curves for line in c.lines):
        (word,) = line.direction_marks
        if line is marked:
            assert word.get_text() == "prior mark"
            assert "mark" not in line.info.get(marking, {}) and "word" not in line.info.get(marking, {})
        else:
            assert word.get_text().lower() == line.direction
