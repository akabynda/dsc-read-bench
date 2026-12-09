"""Item 16, base-bend."""
import numpy as np
import pytest

from dscgen import ConfigError, load, make_plot

from .test_points import check_scene

KEY = "base-bend"


def cfg_with(bend, **base):
    cfg = load().only([KEY]).set(KEY, bend=bend)
    return cfg.set("base", **base) if base else cfg


def reference(**base):
    return load().set("base", **base) if base else load()


def test_bow_is_the_drawn_share_with_the_width_rule():
    base = dict(baseline=["curved"], noise=["low"])
    cfg, ref = cfg_with([0.2, 0.7], **base), reference(**base)
    signs, wide, narrow, steps = set(), 0, 0, 0
    for seed in range(40):
        s, b = make_plot(cfg, seed), make_plot(ref, seed)
        c, c0 = s.curves[0], b.curves[0]
        u = (c.T - s.window.mid) / (s.window.width / 2)
        delta, rest = np.polyfit(u**2, c.clean - c0.clean, 1)  # the change of the u² term
        assert abs(rest) < 1e-9 * c.highest.height
        bow = c0.baseline_parts[0].bow + delta
        (d,), (sign,) = c.info[KEY]["bend"], c.info[KEY]["sign"]
        top = c.highest
        mu = 1.0 if top.is_step else min(1.0, (10 / top.p["width_K"]) ** 2)
        assert 0.2 <= d <= 0.7
        assert bow == pytest.approx(sign * mu * d * top.height, rel=1e-6)
        signs.add(sign)
        steps += top.is_step
        wide += mu < 1
        narrow += mu == 1 and not top.is_step
    assert signs == {-1, 1} and steps and wide and narrow


def test_straight_baselines_stay_straight():
    for baseline in ("flat", "sloped"):
        base = dict(baseline=[baseline])
        for seed in range(4):
            s, b = make_plot(cfg_with([0.2, 0.7], **base), seed), make_plot(reference(**base), seed)
            assert np.array_equal(s.curves[0].clean, b.curves[0].clean) and KEY not in s.curves[0].info


def test_answers_and_events_do_not_change():
    base = dict(baseline=["curved"])
    for seed in range(4):
        s, b = make_plot(cfg_with([0.2, 0.7], **base), seed), make_plot(reference(**base), seed)
        assert [e.truth for e in s.curves[0].drawn_events] == [e.truth for e in b.curves[0].drawn_events]
        assert s.curves[0].events[0].p == b.curves[0].events[0].p


def test_off_by_p_is_the_base_plot():
    for seed in range(4):
        assert make_plot(load().only([KEY]).set(KEY, p=0), seed).output == make_plot(load(), seed).output


def test_points_stay_on_the_ink():
    cfg = cfg_with([0.05, 0.6], baseline=["curved"], noise=["low"])
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(12)) == 12


def test_limits():
    with pytest.raises(ConfigError, match="below the limit"):
        cfg_with([-0.1, 0.5])
    with pytest.raises(ConfigError, match="A = 2 > B = 1"):
        cfg_with([2, 1])
