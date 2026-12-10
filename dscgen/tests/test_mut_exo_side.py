"""Item 83, exo-side."""
import pytest

from dscgen import ConfigError, load, make_plot

from .helpers_labels import probe, probing
from .helpers_pixels import check_on_ink


def test_the_named_side_has_the_same_meaning_as_exo():
    """exo up is endo down: whatever side is named, it names where heat is given off or taken up on this plot."""
    with probing() as cfg:
        for named in ("exo", "endo", "both"):
            for seed in range(14):
                s = make_plot(cfg(["exo-side"], **{"exo-side": {"named": [named]}}), seed)
                up = s.units.exo_up
                exo, endo = f"exo {'up' if up else 'down'}", f"endo {'down' if up else 'up'}"
                want = {"exo": exo, "endo": endo, "both": f"{exo}, {endo}"}[named]
                assert probe(s)["ylabel"].endswith(f", {want}"), (named, probe(s)["ylabel"])


def test_the_named_side_matches_the_drawn_peaks():
    """A peak of the exo type is drawn up when the note says exo up (or endo down), an endo peak is drawn the other
    way, as the label says for whichever side it names."""
    import numpy as np
    seen = 0
    with probing() as cfg:
        for named in ("exo", "endo", "both"):
            for seed in range(30):
                s = make_plot(cfg(["exo-side"], **{"exo-side": {"named": [named]}}), seed)
                c = s.curves[0]
                ev = c.drawn_events[0]
                if ev.is_step:
                    continue
                at = ev.truth["peak_C"]
                drawn = float(np.interp(at, c.T, c.y_map(c.clean))
                              - np.interp(at, c.T, c.y_map(c.clean - ev.profile(c.T))))
                claims = dict(w.split() for w in probe(s)["ylabel"].split(", ")[-(2 if named == "both" else 1):])
                for side, way in claims.items():  # the side named by a peak's own type is drawn the way the note says
                    assert (way == "up") == ((drawn > 0) == (side == ev.direction)), (named, side, way, drawn)
                seen += 1
    assert seen > 30


def test_exo_is_the_base():
    cfg = load().only(["exo-side"]).set("exo-side", named=["exo"])
    assert make_plot(cfg, 9).output == make_plot(load(), 9).output


def test_points_on_ink():
    for named in ("endo", "both"):
        for seed in range(3):
            cfg = load().only(["exo-side"]).set("exo-side", named=[named]).set("base", noise="low")
            assert check_on_ink(make_plot(cfg, seed))


def test_limits():
    with pytest.raises(ConfigError, match="not among the options"):
        load().set("exo-side", named=["neither"])
