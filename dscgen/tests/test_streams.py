"""Random streams: a mutator, its p, and the base draw from separate streams; the same config and seed give the same
plot."""
from dataclasses import replace

import numpy as np
import pytest

from dscgen import MUTATORS, load, make_plot
from dscgen.mutator import MutatorRun

from .helpers import with_test_mutators


def test_streams_are_independent_of_item_number():
    for m in MUTATORS.values():
        for seed in (42, [42, 11, 1, 0]):
            a = MutatorRun(m, {"p": 0.5}, seed)
            b = MutatorRun(replace(m, number=999), {"p": 0.5}, seed)
            assert a.applied == b.applied and np.array_equal(a.rng.random(8), b.rng.random(8)), m.key


def base_draws(scene):
    ev = scene.curves[0].events[0]
    return (scene.knobs, scene.mass_mg, ev.kind, ev.height, ev.p["width_K"], ev.p["offset"],
            scene.curves[0].noise_values.tolist())


def test_turning_a_mutator_on_changes_no_other_draw():
    with with_test_mutators() as cfg:
        for seed in range(10):
            alone = make_plot(cfg.only(["test-float"]), seed)
            both = make_plot(cfg.only(["test-float", "test-int"]), seed)
            off = make_plot(cfg.only([]), seed)
            assert alone.runs["test-float"].values == both.runs["test-float"].values
            assert base_draws(alone) == base_draws(both) == base_draws(off)


def test_p_changes_only_whether_the_mutator_is_applied():
    with with_test_mutators() as cfg:
        cfg = cfg.only(["test-float", "test-int"])
        half = cfg.set("test-int", p=0.5)
        applied = []
        for seed in range(40):
            a, b = make_plot(cfg, seed), make_plot(half, seed)
            assert a.runs["test-float"].values == b.runs["test-float"].values
            assert base_draws(a) == base_draws(b)
            applied.append(b.runs["test-int"].applied)
            if b.runs["test-int"].applied:
                assert a.runs["test-int"].values == b.runs["test-int"].values
            else:
                assert b.runs["test-int"].values == {}
        assert 10 < sum(applied) < 30  # about half of 40
        zero = cfg.set("test-int", p=0)
        assert not any(make_plot(zero, s).runs["test-int"].applied for s in range(10))


def test_draws_stay_in_their_intervals():
    with with_test_mutators() as cfg:
        cfg = cfg.only(["test-float", "test-int"]).set("test-int", k=[4, 6])
        xs, ks = [], []
        for seed in range(60):
            runs = make_plot(cfg, seed).runs
            xs += runs["test-float"].values["x"]
            ks += runs["test-int"].values["k"]
        assert all(0.2 <= x <= 0.7 for x in xs) and len(xs) == 120
        assert set(ks) == {4, 5, 6}


def test_same_config_and_seed_give_the_same_bytes():
    with with_test_mutators() as cfg:
        cfg = cfg.only(["test-float", "test-events", "test-curves"])
        for seed in (3, 4):
            a, b = make_plot(cfg, seed), make_plot(cfg, seed)
            assert a.output == b.output
            assert np.array_equal(a.image.xy, b.image.xy)


def test_seeds_must_fit_32_bits():
    for bad in (-1, 2**32, 1.5, True):
        with pytest.raises(ValueError, match="seeds are integers"):
            make_plot(load(), bad)
    make_plot(load(), 2**32 - 1)
