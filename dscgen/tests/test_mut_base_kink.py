"""Item 19, base-kink."""
import numpy as np
import pytest

from dscgen import ConfigError, load, make_plot

from .helpers import with_test_mutators
from .test_points import check_scene

KEY = "base-kink"
PEAKS = dict(event=["melting", "crystallization"], noise=["low"])


def cfg_with(kink, **base):
    cfg = load().only([KEY]).set(KEY, kink=kink)
    return cfg.set("base", **base) if base else cfg


def added(seed, kink=(0.3, 1.0), extra=None, **base):
    keys = [KEY] + ([extra] if extra else [])
    with with_test_mutators() as cfg:
        cfg = cfg.only(keys).set(KEY, kink=list(kink))
        ref = cfg.only([extra] if extra else [])
        if base:
            cfg, ref = cfg.set("base", **base), ref.set("base", **base)
        s, b = make_plot(cfg, seed), make_plot(ref, seed)
    return s, b, s.curves[0].clean - b.curves[0].clean


def test_line_is_zero_at_the_top_and_has_the_drawn_slope_after_it():
    signs, fitted = set(), 0
    for seed in range(20):
        s, b, d = added(seed, **PEAKS)
        c, (ev,) = s.curves[0], s.curves[0].drawn_events
        (share,), (sign,) = ev.info[KEY]["kink"], ev.info[KEY]["sign"]
        assert 0.3 <= share <= 1.0
        top, W = ev.truth["peak_C"], s.window.width
        slope = sign * share * ev.height / W                   # per K
        assert abs(d[0]) < 1e-9 * ev.height                    # nothing before the peak
        assert d[-1] == pytest.approx(slope * (c.T[-1] - top), rel=1e-9)
        assert np.interp(top, c.T, d) == pytest.approx(0, abs=0.01 * share * ev.height)
        late = c.T > top + 3 * ev.p["width_K"] + 25            # the area has all gone by: a straight line
        if late.sum() > 50:
            assert np.polyfit(c.T[late], d[late], 1)[0] == pytest.approx(slope, rel=0.02)
            fitted += 1
        signs.add(sign)
    assert signs == {-1, 1} and fitted >= 5


def test_on_cooling_the_distance_runs_with_the_recording():
    for seed in range(8):
        s, b, d = added(seed, extra="test-direction", **PEAKS)
        c, (ev,) = s.curves[0], s.curves[0].drawn_events
        assert c.direction == "cooling"
        top, W = ev.truth["peak_C"], s.window.width
        slope = ev.info[KEY]["sign"][0] * ev.info[KEY]["kink"][0] * ev.height / W
        assert d[0] == pytest.approx(slope * (top - c.T[0]), rel=1e-9) and abs(d[-1]) < 1e-9 * ev.height


def test_steps_get_none_and_answers_stay():
    for seed in range(6):
        s, b, d = added(seed, event=["glass_transition"])
        assert np.all(d == 0) and KEY not in s.curves[0].events[0].info
    for seed in range(6):
        s, b, d = added(seed, **PEAKS)
        assert [e.truth for e in s.curves[0].drawn_events] == [e.truth for e in b.curves[0].drawn_events]


def test_off_by_p_is_the_base_plot():
    for seed in range(4):
        assert make_plot(load().only([KEY]).set(KEY, p=0), seed).output == make_plot(load(), seed).output


def test_points_stay_on_the_ink():
    cfg = cfg_with([0.1, 1.5], **PEAKS)
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(12)) == 12


def test_limits():
    with pytest.raises(ConfigError, match="below the limit"):
        cfg_with([-0.1, 0.5])
    with pytest.raises(ConfigError, match="A = 2 > B = 1"):
        cfg_with([2, 1])
