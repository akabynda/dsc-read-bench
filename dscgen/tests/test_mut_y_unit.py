"""Item 47, y-unit."""
import numpy as np
import pytest

from dscgen import ConfigError, load, make_plot

from .helpers_labels import label_rows
from .helpers_pixels import check_on_ink

UNITS = ("W/g", "mW/mg", "mW", "µV/mg", "a.u.")


def cfg47(unit=UNITS, factor=(0.1, 100), keys=("y-unit",)):
    return load().only(list(keys)).set("y-unit", unit=list(unit), factor=factor if isinstance(factor, int) else list(factor))


def multiplier(s):
    """What each unit multiplies the W/g curve by, from the plot's own unit and the drawn factor."""
    (unit,) = s.runs["y-unit"].values["unit"]
    if unit == "mW":
        return [c.mass_mg for c in s.curves]
    if unit in ("µV/mg", "a.u."):
        return [s.runs["y-unit"].values["factor"][0]] * len(s.curves)
    return [1.0] * len(s.curves)


def test_each_unit_draws_the_curve_as_the_item_says():
    seen = set()
    for seed in range(40):
        s = make_plot(cfg47(factor=(0.1, 100)).set("base", noise="low"), seed)
        (unit,) = s.runs["y-unit"].values["unit"]
        seen.add(unit)
        sign = 1 if s.units.exo_up else -1
        (c,), (k,) = s.curves, multiplier(s)
        assert np.allclose(c.y, sign * k * c.noisy, rtol=1e-12, atol=0)
        assert s.spec.ylabel.text().startswith(f"Heat flow ({unit})") and s.units.y_unit == unit
        assert (unit in ("µV/mg", "a.u.")) == ("factor" in s.runs["y-unit"].values)  # λ is drawn only for these
    assert seen == set(UNITS)


def test_columns_follow_what_is_drawn():
    """y_unit, event_y and the vertical limits are those of the drawn curve; ΔH and temperatures stay."""
    for seed in range(30):
        s, base = make_plot(cfg47(), seed), make_plot(load(), seed)
        (r,), (r0,) = label_rows(s), label_rows(base)
        (c,), (k,) = s.curves, multiplier(s)
        assert r["y_unit"] == s.units.y_unit
        ev = c.drawn_events[0]
        T = ev.truth["tg_C"] if ev.is_step else ev.truth["peak_C"]
        sign = 1 if s.units.exo_up else -1
        assert r["event_y"] == pytest.approx(sign * k * float(np.interp(T, c.T, c.clean)), rel=1e-9)
        lo, hi = c.y.min(), c.y.max()  # matplotlib's margins: 5 % of the data's range each side
        assert r["ylim0"] == pytest.approx(lo - 0.05 * (hi - lo), rel=1e-6, abs=1e-12)
        assert r["ylim1"] == pytest.approx(hi + 0.05 * (hi - lo), rel=1e-6, abs=1e-12)
        for key in ("onset_C", "peak_C", "tg_C", "dH", "xlim0", "xlim1", "x_unit"):
            assert r[key] == r0[key], key


def test_mw_uses_each_curves_own_mass_and_the_factor_is_one_for_all_curves():
    keys = ("y-unit", "curve-count")
    for unit in ("mW", "a.u."):
        for seed in range(6):
            cfg = cfg47([unit], (2, 5), keys).set("curve-count", count=[3, 4])
            s = make_plot(cfg, seed)
            assert len(s.curves) >= 3 and len({c.mass_mg for c in s.curves}) > 1
            ratios = {round(float(np.median(c.y_clean / (c.clean + c.shift))) * (1 if s.units.exo_up else -1), 9)
                      for c in s.curves}
            if unit == "a.u.":
                assert ratios == {round(s.runs["y-unit"].values["factor"][0], 9)}
            else:
                assert ratios == {round(c.mass_mg, 9) for c in s.curves}
            for c in s.curves:
                assert np.allclose(c.y, (1 if s.units.exo_up else -1) * multiplier(s)[c.index] * (c.noisy + c.shift),
                                   rtol=1e-12, atol=0)
            check_on_ink(s)


def test_points_on_ink():
    for unit in UNITS:
        for seed in range(4):
            assert check_on_ink(make_plot(cfg47([unit], (0.1, 100)).set("base", noise="low"), seed))


def test_limits_of_the_factor():
    for bad in (0, [0, 1], [-1, 2], [3, 2]):
        with pytest.raises(ConfigError):
            cfg47(factor=bad)
    for good in ([1e-6, 1e-6], [1e6, 1e6]):
        assert make_plot(cfg47(["a.u."], good), 0).runs["y-unit"].values["factor"] == good[:1]
    with pytest.raises(ConfigError, match="not among the options"):
        cfg47(["W"])
