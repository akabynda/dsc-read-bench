"""Item 18, base-level."""
import numpy as np
import pytest

from dscgen import ConfigError, load, make_plot

from .helpers import with_test_mutators
from .test_points import check_scene

KEY = "base-level"
PEAKS = dict(event=["melting", "crystallization"], noise=["low"])


def cfg_with(shift, **base):
    cfg = load().only([KEY]).set(KEY, shift=shift)
    return cfg.set("base", **base) if base else cfg


def added(seed, shift=(0.2, 0.6), extra=None, **base):
    """The plot, the base plot, and what the mutator added to the first curve's noise-free curve."""
    keys = [KEY] + ([extra] if extra else [])
    with with_test_mutators() as cfg:
        cfg = cfg.only(keys).set(KEY, shift=list(shift))
        ref = cfg.only([extra] if extra else [])
        if base:
            cfg, ref = cfg.set("base", **base), ref.set("base", **base)
        s, b = make_plot(cfg, seed), make_plot(ref, seed)
    return s, b, s.curves[0].clean - b.curves[0].clean


def peak_share(ev, fine):
    """The share of the peak's area up to each temperature, by a plain cumulative sum (midpoint rule)."""
    y = np.abs(ev.profile(fine))
    return (np.cumsum(y) - y / 2) / y.sum()


def test_shift_grows_with_the_area_to_the_drawn_share_of_the_peak_height():
    signs = set()
    for seed in range(20):
        s, b, d = added(seed, **PEAKS)
        c, (ev,) = s.curves[0], s.curves[0].drawn_events
        (share,), (sign,) = ev.info[KEY]["shift"], ev.info[KEY]["sign"]
        assert 0.2 <= share <= 0.6
        amp = sign * share * ev.height
        assert abs(d[0]) < 1e-9 * ev.height                    # nothing before the peak
        assert d[-1] == pytest.approx(amp, rel=1e-9)           # the whole shift after it
        assert np.all(np.diff(sign * d) >= -1e-12)             # grows, so no jump
        assert np.abs(np.diff(d)).max() < 0.1 * abs(amp)       # between two recorded points, little of it
        expected = amp * np.interp(c.T, c.fine, peak_share(ev, c.fine))
        assert np.allclose(d, expected, atol=2e-4 * abs(amp))  # the cumulative area, worked out another way
        signs.add(sign)
    assert signs == {-1, 1}


def test_halfway_through_the_area_is_halfway_through_the_shift():
    for seed in range(8):
        s, b, d = added(seed, **PEAKS)
        c, (ev,) = s.curves[0], s.curves[0].drawn_events
        share = peak_share(ev, c.fine)
        t_half = c.fine[np.searchsorted(share, 0.5)]
        assert np.interp(t_half, c.T, d) == pytest.approx(d[-1] / 2, rel=1e-2)


def test_steps_are_not_shifted_and_answers_stay():
    for seed in range(6):
        s, b, d = added(seed, event=["glass_transition"])
        assert np.all(d == 0) and KEY not in s.curves[0].events[0].info
    for seed in range(6):
        s, b, d = added(seed, **PEAKS)
        assert [e.truth for e in s.curves[0].drawn_events] == [e.truth for e in b.curves[0].drawn_events]


def test_on_cooling_the_shift_follows_the_recording():
    for seed in range(8):
        s, b, d = added(seed, extra="test-direction", **PEAKS)
        c, (ev,) = s.curves[0], s.curves[0].drawn_events
        assert c.direction == "cooling"
        amp = ev.info[KEY]["sign"][0] * ev.info[KEY]["shift"][0] * ev.height
        assert d[0] == pytest.approx(amp, rel=1e-9) and abs(d[-1]) < 1e-9 * ev.height  # the cold side is recorded last


def test_every_peak_of_a_curve_has_its_own_shift():
    cfg = load().only([KEY, "event-number"]).set("event-number", count=[3, 3]).set("base", event=["melting"])
    s = make_plot(cfg.set(KEY, shift=[0.1, 0.5]), 1)
    shifts = [ev.info[KEY]["shift"][0] for ev in s.curves[0].drawn_events]
    assert len(set(shifts)) == 3
    ref = make_plot(load().only(["event-number"]).set("event-number", count=[3, 3]).set("base", event=["melting"]), 1)
    d = s.curves[0].clean - ref.curves[0].clean
    total = sum(ev.info[KEY]["sign"][0] * ev.info[KEY]["shift"][0] * ev.height for ev in s.curves[0].drawn_events)
    assert d[-1] == pytest.approx(total, rel=1e-9)


def test_off_by_p_is_the_base_plot():
    for seed in range(4):
        assert make_plot(load().only([KEY]).set(KEY, p=0), seed).output == make_plot(load(), seed).output


def test_points_stay_on_the_ink():
    cfg = cfg_with([0.05, 0.9], **PEAKS)
    assert sum(check_scene(make_plot(cfg, seed)) for seed in range(12)) == 12


def test_limits():
    for bad in ([-0.1, 0.5], [0.1, 1], [0.1, 1.5]):
        with pytest.raises(ConfigError):
            cfg_with(bad)
    cfg_with([0, 0.99])
    with pytest.raises(ConfigError, match="A = 0.5 > B = 0.1"):
        cfg_with([0.5, 0.1])
