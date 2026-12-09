"""Item 22, jump; and every mutator of the base group together."""
import numpy as np
import pytest

from dscgen import ConfigError, PlotFailed, load, make_plot

from .helpers import with_test_mutators
from .test_points import check_scene

KEY = "jump"


def cfg_with(count=(1, 3), size=(0.1, 0.5), after=("stays", "returns"), length=(0.03, 0.3), **base):
    cfg = load().only([KEY]).set(KEY, count=list(count), size=list(size), after=list(after), length=list(length))
    return cfg.set("base", **base) if base else cfg


def added(seed, extra=None, **kw):
    keys = [KEY] + ([extra] if extra else [])
    with with_test_mutators() as cfg:
        cfg = cfg.only(keys).set(KEY, **{k: list(v) for k, v in dict(
            {"count": (1, 3), "size": (0.1, 0.5), "after": ("stays", "returns"), "length": (0.03, 0.3)}, **kw).items()})
        s, b = make_plot(cfg, seed), make_plot(cfg.only([extra] if extra else []), seed)
    return s, s.curves[0].clean - b.curves[0].clean


def jumps(c):
    """The drawn jumps: (place, signed size, 'stays' or 'returns', tau share)."""
    info, taus = c.info[KEY], iter(c.info[KEY].get("length", []))
    return [(t, sign * j * c.highest.height, after, next(taus) if after == "returns" else None)
            for t, sign, j, after in zip(info["place_C"], info["sign"], info["size"], info["after"])]


def test_a_jump_that_stays_is_vertical_and_has_the_drawn_size():
    for seed in range(12):
        s, d = added(seed, count=(1, 1), after=("stays",))
        c = s.curves[0]
        ((t, amp, _, _),) = jumps(c)
        lo, hi = s.window.start, s.window.start + s.window.width
        assert lo <= t <= hi and 0.1 <= abs(amp) / c.highest.height <= 0.5
        assert np.allclose(d, amp * (c.T >= t), atol=1e-12)
        step = np.diff(d)
        big = np.abs(step) > 1e-9 * abs(amp)
        assert big.sum() == 1 and abs(step[big][0]) == pytest.approx(abs(amp))  # the whole size in one recorded step


def test_a_jump_that_returns_decays_from_its_size():
    for seed in range(8):
        s, d = added(seed, count=(1, 1), after=("returns",))
        c = s.curves[0]
        ((t, amp, _, tau),) = jumps(c)
        W = s.window.width
        assert 0.03 <= tau <= 0.3
        assert np.allclose(d, np.where(c.T >= t, amp * np.exp(-np.abs(c.T - t) / (tau * W)), 0), atol=1e-12)
        i = np.searchsorted(c.T, t)
        assert abs(amp) * np.exp(-0.1 / (tau * W)) <= abs(d[i]) <= abs(amp)  # the first point after it is at most 0.1 K on


def test_several_jumps_add_up_each_with_its_own_numbers():
    seen = set()
    for seed in range(20):
        s, d = added(seed, count=(3, 3))
        c = s.curves[0]
        js = jumps(c)
        assert len(js) == 3 and len({t for t, *_ in js}) == 3
        want = sum(np.where(c.T >= t, amp * (1 if after == "stays" else np.exp(-np.abs(c.T - t) / (tau * s.window.width))),
                            0) for t, amp, after, tau in js)
        assert np.allclose(d, want, atol=1e-12)
        seen.update(after for _, _, after, _ in js)
    assert seen == {"stays", "returns"}


def test_count_is_drawn_per_curve_in_its_interval():
    cfg = load().only([KEY, "curve-count"]).set("curve-count", count=[4, 4]).set(KEY, count=[1, 3])
    s = make_plot(cfg, 2)
    counts = [len(c.info[KEY]["size"]) for c in s.curves]
    assert all(1 <= n <= 3 for n in counts) and len(set(counts)) > 1


def test_on_cooling_the_colder_points_follow_the_jump():
    for seed in range(6):
        s, d = added(seed, extra="test-direction", count=(1, 1), after=("stays",))
        c = s.curves[0]
        assert c.direction == "cooling"
        ((t, amp, _, _),) = jumps(c)
        assert np.allclose(d, amp * (c.T <= t), atol=1e-12)


def test_answers_do_not_change_and_off_is_the_base():
    for seed in range(4):
        s, b = make_plot(cfg_with(), seed), make_plot(load(), seed)
        assert [e.truth for e in s.curves[0].drawn_events] == [e.truth for e in b.curves[0].drawn_events]
        assert make_plot(load().only([KEY]).set(KEY, p=0), seed).output == b.output


def test_points_stay_on_the_ink():
    cfg = cfg_with(count=(1, 4), noise=["low"])
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(12)) == 12


def test_limits():
    good = dict(count=[1, 3], size=[0.1, 0.5], after=["stays"], length=[0.05, 0.1])
    load().set(KEY, **good)
    for name, bad in (("count", [0, 3]), ("count", [1.5, 3]), ("size", [0, 0.5]), ("after", ["vanishes"]),
                      ("length", [0, 0.1]), ("length", [0.1, 1])):
        with pytest.raises(ConfigError):
            load().set(KEY, **{**good, name: bad})
    with pytest.raises(ConfigError, match="A = 3 > B = 1"):
        load().set(KEY, count=[3, 1])


ALL = ["base-slope", "base-bend", "base-wander", "base-level", "base-kink", "start-hook", "jump",
       "event-number", "curve-count"]


def test_all_together_with_several_events_and_curves():
    cfg = load().only(ALL).set("event-number", count=[1, 4]).set("curve-count", count=[1, 3]).set("base", noise=["low"])
    made = checked = 0
    for seed in range(14):
        try:
            s = make_plot(cfg, seed)
        except PlotFailed:
            continue
        made += 1
        checked += check_scene(s)
        for c in s.curves:
            assert np.all(np.isfinite(c.noisy))
            assert all(ev.truth is not None for ev in c.drawn_events)
    assert made >= 12 and checked >= 12
