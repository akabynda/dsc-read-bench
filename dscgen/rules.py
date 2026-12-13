"""Per-panel defaults, mutator replacements and the ranges used for individual draws."""
import math


def _bounds(lo, hi):
    """Keep unbounded ends distinguishable in strict JSON."""
    return [v if math.isfinite(v) else ("-inf" if v < 0 else "inf") for v in (lo, hi)]


class Rules:
    """Read rules as attributes. Use set() to attribute each change to its stage or mutator."""

    def __init__(self):
        self._owners = {}
        self._history = []
        self._constraints = []

    def owner(self, name):
        return self._owners.get(name)

    def set(self, owner, name, value):
        """Install a value or callback. An unchanged value keeps its previous owner."""
        if name.startswith("_") or hasattr(type(self), name):
            raise ValueError(f"reserved rule name {name!r}")
        previous = self.owner(name)
        if previous is not None and getattr(self, name) == value:
            return
        object.__setattr__(self, name, value)
        self._owners[name] = owner
        entry = dict(owner=owner, name=name, replaces=previous)
        if callable(value):
            entry["callback"] = getattr(value, "__name__", type(value).__name__)
        else:
            entry["value"] = value
        self._history.append(entry)

    def __setattr__(self, name, value):
        if name.startswith("_"):
            object.__setattr__(self, name, value)
        else:  # Existing extensions can still assign scene.rules.name directly.
            self.set("custom", name, value)

    def constrain(self, owner, parameter, requested, allowed, reason, **scope):
        """Intersect two closed ranges for this draw. Only a stricter range goes in the record."""
        a, b = requested
        c, d = allowed
        lo, hi = max(a, c), min(b, d)
        if not (a <= b and c <= d and lo <= hi):
            from .scene import PlotFailed
            raise PlotFailed(f"{owner}.{parameter}: requested [{a}, {b}], allowed [{c}, {d}] "
                             f"have no common value ({reason}, {scope})")
        if lo != a or hi != b:
            self._constraints.append(dict(owner=owner, parameter=parameter, requested=_bounds(a, b),
                                          allowed=_bounds(c, d), effective=_bounds(lo, hi), reason=reason,
                                          scope=scope))
        return lo, hi

    def record(self):
        """The ordered writes and the actual restrictions, without executable objects."""
        return dict(history=self._history, constraints=self._constraints)
