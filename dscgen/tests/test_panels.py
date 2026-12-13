"""Figures of panels: panel 0 is the plot itself; further panels are made on their own streams, share the look, the
text styles and shared mutators, and are drawn into one figure that the image stage changes once."""
import csv
import json

import numpy as np
import pytest

from dscgen import MUTATORS, PlotFailed, generate, make_plot
from dscgen.labels import columns, record, rows

from .helpers import with_test_mutators

EVENTS = ["melting", "crystallization", "glass_transition"]


def test_one_panel_is_the_plot():
    with with_test_mutators() as cfg:
        for seed in range(3):
            base = make_plot(cfg, seed)
            s = make_plot(cfg.only(["test-panels"]).set("test-panels", rows=[1, 1], cols=[1, 1]), seed)
            assert s.panels == [s] and s.output == base.output
            assert rows(s, "x.png", columns(MUTATORS)) == rows(base, "x.png", columns(MUTATORS))
            a, b = record(s, "x.png"), record(base, "x.png")
            assert a.pop("config_sha256") != b.pop("config_sha256")  # distinct configs, identical images
            assert a.pop("scene_id") != b.pop("scene_id")
            assert a.pop("applied_keys") == ["test-panels"] and b.pop("applied_keys") == []
            assert "panels" not in a and {k: v for k, v in a.items() if k != "mutators"} == \
                {k: v for k, v in b.items() if k != "mutators"}


def test_panels_share_the_look_and_draw_the_rest_on_their_own():
    with with_test_mutators() as cfg:
        cfg = cfg.only(["test-panels"]).set("base", event=EVENTS, noise="low")
        differ = 0
        for seed in range(4):
            s, alone = make_plot(cfg, seed), make_plot(cfg.only([]), seed)
            assert [p.panel for p in s.panels] == [0, 1, 2, 3]
            assert [p.key for p in s.panels] == [seed] + [[seed, 11, p, 0] for p in (1, 2, 3)]
            w, h = s.spec.figsize
            assert s.image.size == (int(w * 2 * s.spec.dpi), int(h * 2 * s.spec.dpi))  # the look's size, 2 by 2
            assert len({p.knobs["style"] for p in s.panels}) == 1
            differ += any({k: v for k, v in p.knobs.items() if k != "style"}
                          != {k: v for k, v in s.knobs.items() if k != "style"} for p in s.panels[1:])
            # panel 0 is the plot alone: the same curve and right answers, drawn smaller
            assert np.array_equal(s.curves[0].noisy, alone.curves[0].noisy)
            assert [e.truth for e in s.curves[0].drawn_events] == [e.truth for e in alone.curves[0].drawn_events]
            out = rows(s, "x.png", columns(MUTATORS))
            assert len(out) == sum(len(c.drawn_events) for p in s.panels for c in p.curves)
            boxes = {}
            for r in out:
                p = s.panels[r["panel"]]
                assert r["n_curves"] == len(p.curves) and r["units"] == p.knobs["units"]
                assert (r["ax_left"], r["ax_bottom"], r["ax_w"], r["ax_h"]) == p.geometry["pos"]
                boxes[r["panel"]] = (r["box_tl_x"], r["box_tl_y"], r["box_br_x"], r["box_br_y"])
                kind = "tg" if r["event"] == "glass_transition" else "peak"
                assert r[f"{kind}_inside_box"] and r[f"{kind}_inside_image"]  # inside its own panel's box
                assert r["box_tl_x"] <= r[f"{kind}_x"] <= r["box_br_x"]
            assert len(boxes) == 4
            for p, (x0, y0, x1, y1) in boxes.items():  # each box in its place of the grid, row by row
                for q, (u0, v0, u1, v1) in boxes.items():
                    if p % 2 < q % 2:
                        assert x1 < u0
                    if p // 2 < q // 2:
                        assert y1 < v0
        assert differ  # the other knobs are the panels' own


def test_text_styles_are_each_panels_own_and_the_record_matches_the_image():
    """A style mutator not declared shared draws a size per panel, and each panel shows its own; a shared one draws one
    size, shown in every panel."""
    with with_test_mutators() as cfg:
        differ = 0
        for key in ("test-own-size", "test-shared-size"):
            for seed in range(3):
                s = make_plot(cfg.only(["test-panels", key]), seed)
                assert all(p.texts.styles is not s.texts.styles for p in s.panels[1:])
                rec = record(s, "x.png")
                recorded = [rec["mutators"][key]["size"][0]] + [q["mutators"][key]["size"][0] for q in rec["panels"]]
                assert [p.info["drawn_sizes"] for p in s.panels] == [[float(v)] for v in recorded], (key, seed)
                if key == "test-shared-size":
                    assert len(set(recorded)) == 1
                differ += len(set(recorded)) > 1
        assert differ  # a style not shared differs between panels


def test_shared_mutators_draw_the_same_in_every_panel():
    with with_test_mutators() as cfg:
        cfg = cfg.only(["test-panels", "test-shared-size", "test-float"])
        own = 0
        for seed in range(3):
            s = make_plot(cfg, seed)
            sizes = {p.runs["test-shared-size"].values["size"][0] for p in s.panels}
            assert len(sizes) == 1 and all(p.info["size"] in sizes for p in s.panels)
            own += len({p.runs["test-float"].values["x"][0] for p in s.panels}) > 1
            rec = record(s, "x.png")
            assert all(q["mutators"]["test-shared-size"] == rec["mutators"]["test-shared-size"] for q in rec["panels"])
        assert own == 3


def test_a_panel_that_cannot_be_made_is_made_again_then_the_figure_fails(tmp_path):
    with with_test_mutators() as cfg:
        cfg = cfg.only(["test-panels", "test-panel-fails"]).set("test-panels", rows=[1, 1], cols=[2, 2])
        s = make_plot(cfg, 5)  # two failed tries, then made on the third stream
        assert s.panels[1].attempt == 2 and s.panels[1].key == [5, 11, 1, 2]
        assert record(s, "x.png")["panels"][0]["tries"] == 3
        never = cfg.set("test-panel-fails", tries=[6, 6])
        with pytest.raises(PlotFailed, match="panel 1 could not be made on 6 streams"):
            make_plot(never, 5)
        out = generate(never.set("test-panel-fails", tries=[5, 6]), 4, 0, tmp_path / "set")
        with open(out / "failed.csv", encoding="utf-8") as fh:
            failed = list(csv.DictReader(fh))
        with open(out / "labels.csv", encoding="utf-8") as fh:
            made = {int(r["seed"]) for r in csv.DictReader(fh)}
        assert {int(f["seed"]) for f in failed} | made == {0, 1, 2, 3} and failed


def test_the_image_stage_runs_once_on_the_whole_figure():
    from dscgen.image import rotation
    with with_test_mutators() as cfg:
        cfg = cfg.only(["test-panels", "test-image-column"]).set("base", event=EVENTS)
        plain = make_plot(cfg, 2)
        s = make_plot(cfg.only(["test-panels", "test-image-column", "test-rotate"]).set("base", event=EVENTS), 2)
        assert "test-rotate" in s.runs and all("test-rotate" not in p.runs for p in s.panels[1:])
        matrix, _ = rotation(plain.image.size, 3)
        assert np.allclose(s.image.xy, plain.image.xy @ matrix[:, :2].T + matrix[:, 2])  # every panel's points
        out = rows(s, "x.png", columns(MUTATORS))
        assert {r["panel"] for r in out} == {0, 1, 2, 3} and {r["t_image"] for r in out} == {s.image.size[0]}


def test_strips_and_panels_do_not_mix():
    with with_test_mutators() as cfg:
        with pytest.raises(ValueError, match="make_figure"):
            make_plot(cfg.only(["test-panels", "test-strips"]), 1)


def test_a_right_axis_inside_a_panel():
    with with_test_mutators() as cfg:
        cfg = cfg.only(["test-panels", "test-curves", "test-right-axis"]).set("test-curves", k=[2, 2])
        s = make_plot(cfg, 3)
        right = [r for r in rows(s, "x.png", columns(MUTATORS)) if r["axis"] == "right"]
        assert {r["panel"] for r in right} == {0, 1, 2, 3}
        for r in right:
            g = s.panels[r["panel"]].geometry["axes"]["right"]
            assert (r["ylim0"], r["ylim1"]) == g["ylim"] and r["ax_left"] == g["pos"][0]


def test_generate_writes_every_panel(tmp_path):
    with with_test_mutators() as cfg:
        out = generate(cfg.only(["test-panels"]).set("test-panels", rows=[1, 1], cols=[3, 3]), 2, 10, tmp_path / "set")
        with open(out / "labels.csv", encoding="utf-8") as fh:
            labels = list(csv.DictReader(fh))
        with open(out / "plots.jsonl", encoding="utf-8") as fh:
            records = [json.loads(line) for line in fh]
        assert len(records) == 2 and all(r["grid"] == [1, 3] and len(r["panels"]) == 2 for r in records)
        assert [r["panel"] for r in records[0]["panels"]] == [1, 2]
        assert {(r["seed"], r["panel"]) for r in labels} == {(s, p) for s in ("10", "11") for p in ("0", "1", "2")}
