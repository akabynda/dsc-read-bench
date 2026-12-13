"""Item 26, scan-rate: each curve's rate is drawn from a list of rates, one for all curves or one per curve, and its
events are multiplied by rate / 10 K/min; baseline and noise stay. The events are scaled once the core has placed and
lifted them, so the lift to 1/5 of the highest acts on the events as at 10 K/min and a curve twice as fast has events
twice as high. ΔH divides the area by the curve's own rate (stages.truth_of), so it does not change. The title lists
the rates from the curves (draw.Title): one number if they are all equal."""
import math

from .._bench import generator
from ..mutator import Mutator
from ..params import Choice, ConfigError

BASE_RATE = generator.HEATING_RATE_K_PER_S * 60  # K/min, the generator's 10 K/min
SCOPES = ("one for all", "per curve")


class Rates:
    """A finite list of different rates in K/min, each a finite number > 0; one is drawn, each equally likely."""
    kind = "rates"

    def validate(self, value, where):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            value = [value]
        if not isinstance(value, (list, tuple)) or not value:
            raise ConfigError(f"{where}: expected a non-empty list of rates, K/min")
        for x in value:
            if not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(x) or x <= 0:
                raise ConfigError(f"{where}: {x!r} is not a rate: rates are finite numbers > 0, K/min")
        if len(set(value)) != len(value):
            raise ConfigError(f"{where}: the list repeats a rate")
        return [float(x) for x in value]

    def draw(self, rng, value):
        return value[int(rng.integers(len(value)))]

    def describe(self):
        return "one of a list of different rates > 0, K/min"


def apply(scene, m):
    scope = m.draw("scope")
    one = m.draw("rate") if scope == "one for all" else None
    for c in scene.curves:
        c.rate_K_per_min = one if one is not None else m.draw("rate")

    def scale(scene):
        for c in scene.curves:
            for ev in c.events:
                ev.p["height"] *= c.rate_K_per_min / BASE_RATE
    scene.on("events_placed", scale)


MUTATOR = Mutator(
    number=26, _stream_id=34, key="scan-rate", stage="events", title="Scan rate", apply=apply,
    params={"rate": Rates(), "scope": Choice(SCOPES)},
)
