"""Item 20, start-hook."""
import numpy as np
import pytest

from dscgen import ConfigError, load, make_plot

from .helpers import with_test_mutators
from .test_points import check_scene

KEY = "start-hook"


def cfg_with(ends, **base):
    cfg = load().only([KEY]).set(KEY, ends=ends, size=[0.2, 0.8], length=[0.03, 0.12])
    return cfg.set("base", **base) if base else cfg


def added(seed, ends, extra=None, **base):
    keys = [KEY] + ([extra] if extra else [])
    with with_test_mutators() as cfg:
        cfg = cfg.only(keys).set(KEY, ends=ends, size=[0.2, 0.8], length=[0.03, 0.12])
        ref = cfg.only([extra] if extra else [])
        if base:
            cfg, ref = cfg.set("base", **base), ref.set("base", **base)
        s, b = make_plot(cfg, seed), make_plot(ref, seed)
    return s, s.curves[0].clean - b.curves[0].clean


def expected(c, window, items, first, last):
    """The sum of exponentials at the edges: items are (end, signed size, share of the window)."""
    out = np.zeros_like(c.T)
    for end, amp, tau in items:
        edge = first if end == "start" else last
        out += amp * np.exp(-np.abs(c.T - edge) / (tau * window))
    return out


def drawn(c, ends):
    info = c.info[KEY]
    return [(end, sign * a * c.highest.height, tau)
            for end, sign, a, tau in zip(ends, info["sign"], info["size"], info["length"])]


def test_each_end_is_an_exponential_from_the_edge_of_the_record():
    for ends, chosen in (("start", ["start"]), ("end", ["end"]), ("both", ["start", "end"])):
        for seed in range(6):
            s, d = added(seed, [ends])
            c = s.curves[0]
            items = drawn(c, chosen)
            for end, amp, tau in items:
                assert 0.2 <= abs(amp) / c.highest.height <= 0.8
            assert np.allclose(d, expected(c, s.window.width, items, c.T[0], c.T[-1]), atol=1e-12 * c.highest.height)
            if ends == "start":
                assert d[0] == pytest.approx(items[0][1]) and abs(d[-1]) < 0.02 * abs(items[0][1])
            if ends == "end":
                assert d[-1] == pytest.approx(items[0][1]) and abs(d[0]) < 0.02 * abs(items[0][1])


def test_the_plot_draws_which_end_and_the_signs_vary():
    seen, signs = set(), set()
    cfg = cfg_with(["start", "end", "both"])
    for seed in range(30):
        s = make_plot(cfg, seed)
        seen.add(len(s.curves[0].info[KEY]["size"]))
        signs.update(s.curves[0].info[KEY]["sign"])
    assert seen == {1, 2} and signs == {-1, 1}


def test_on_cooling_the_start_is_the_hot_edge():
    for seed in range(5):
        s, d = added(seed, ["start"], extra="test-direction")
        c = s.curves[0]
        assert c.direction == "cooling"
        (_, amp, _), = drawn(c, ["start"])
        assert d[-1] == pytest.approx(amp) and abs(d[0]) < 0.02 * abs(amp)
        s, d = added(seed, ["end"], extra="test-direction")
        (_, amp, _), = drawn(s.curves[0], ["end"])
        assert d[0] == pytest.approx(amp)


def test_each_curve_and_edge_has_its_own_numbers():
    cfg = load().only([KEY, "curve-count"]).set("curve-count", count=[3, 3]).set(KEY, ends=["both"], size=[0.1, 0.9],
                                                                                length=[0.02, 0.1])
    s = make_plot(cfg, 4)
    sizes = [x for c in s.curves for x in c.info[KEY]["size"]]
    taus = [x for c in s.curves for x in c.info[KEY]["length"]]
    assert len(sizes) == 6 and len(set(sizes)) == 6 and len(set(taus)) == 6


def test_answers_do_not_change_and_off_is_the_base():
    for seed in range(4):
        s, b = make_plot(cfg_with(["both"]), seed), make_plot(load(), seed)
        assert [e.truth for e in s.curves[0].drawn_events] == [e.truth for e in b.curves[0].drawn_events]
        assert make_plot(load().only([KEY]).set(KEY, p=0), seed).output == b.output


def test_points_stay_on_the_ink():
    cfg = cfg_with(["both"], noise=["low"])
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(12)) == 12


def test_limits():
    base = dict(ends=["start"], size=[0.1, 0.5], length=[0.05, 0.1])
    load().set(KEY, **base)
    for name, bad in (("ends", ["middle"]), ("size", [0, 0.5]), ("size", [-1, 0.5]), ("length", [0, 0.1]),
                      ("length", [0.1, 1])):
        with pytest.raises(ConfigError):
            load().set(KEY, **{**base, name: bad})
    with pytest.raises(ConfigError, match="A = 0.5 > B = 0.1"):
        load().set(KEY, size=[0.5, 0.1])
