"""Boundary checks on the actual protocol, including dormant settings."""
import math

import pytest

from dscgen import ConfigError, load, make_plot


@pytest.fixture(scope="module")
def protocol():
    return load()


def test_invalid_probabilities_on_inactive_steps_are_rejected_atomically(protocol):
    before = protocol.to_dict()
    for p in (False, True, math.nan, math.inf, -math.inf, math.nextafter(0, -1), math.nextafter(1, 2)):
        with pytest.raises(ConfigError, match=r"jpeg\.p: expected a share"):
            protocol.update({"mutators": {"noise-level": {"on": True}, "jpeg": {"on": False, "p": p}}})
        assert protocol.to_dict() == before


def test_open_and_closed_ends_resolve_adjacent_floats(protocol):
    low, high = math.nextafter(0, 1), math.nextafter(1, 0)
    # Configuration alone: a subnormal share need not yield a renderable peak.
    cfg = protocol.set("peak-skew", share=[low, high]).set("event-gap", share=[low, 1])
    assert cfg.mutators["peak-skew"]["share"] == [low, high]
    assert cfg.mutators["event-gap"]["share"] == [low, 1]
    with pytest.raises(ConfigError, match=r"event-gap\.share: B"):
        cfg.set("event-gap", share=[low, math.nextafter(1, 2)])


def test_combined_break_lengths_must_be_strictly_shorter_than_recording(protocol):
    limit = 0.25
    below = math.nextafter(limit, 0)
    cfg = protocol.set("line-breaks", number=[1, 4], length=[0.1, below])
    with pytest.raises(ConfigError, match="breaks together"):
        cfg.set("line-breaks", length=[0.1, limit])
    assert cfg.mutators["line-breaks"]["length"] == [0.1, below]


def test_nonfinite_or_noninteger_seeds_fail_before_assembly(protocol, monkeypatch):
    def unexpected_scene(*args):
        pytest.fail("assembly began before seed validation")

    monkeypatch.setattr("dscgen.pipeline.Scene", unexpected_scene)
    for seed in (math.nan, math.inf, -math.inf, False, 1.0, "1", None):
        with pytest.raises(ValueError, match="seeds are integers"):
            make_plot(protocol, seed)
