"""Kinds of mutator parameters, their limits and their draws.

A parameter's value in the config is what may be drawn from:
  FloatRange, IntRange   [A, B]; a number x means [x, x]. Drawn uniformly (integers: each equally likely).
  Choice                 a non-empty list of allowed options; one is drawn, each equally likely.
  Subset                 a non-empty list of allowed options; a non-empty subset of them is drawn, each equally likely.
  Words                  a finite word list (a dictionary); a mutator draws k different words from it.
"""
import math
from dataclasses import dataclass
from typing import Callable


class ConfigError(ValueError):
    """A config value outside the limits of its item, or not understood."""


def _is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


@dataclass(frozen=True)
class FloatRange:
    """A number drawn from [A, B]. lo and hi are the item's limits on A and B; open means strict (<)."""
    lo: float | None = None
    hi: float | None = None
    lo_open: bool = False
    hi_open: bool = False
    check: Callable | None = None  # extra rule on (A, B): returns an error text or None
    note: str = ""                 # the extra rule in words, for messages and listings
    kind = "float"

    def rule(self):
        left = "" if self.lo is None else f"{self.lo:g} {'<' if self.lo_open else '≤'} "
        right = "" if self.hi is None else f" {'<' if self.hi_open else '≤'} {self.hi:g}"
        return f"{left}A ≤ B{right}" + (f", {self.note}" if self.note else "")

    def _number(self, x, where):
        if not _is_number(x) or not math.isfinite(x):
            raise ConfigError(f"{where}: {x!r} is not a finite number")
        return float(x)

    def validate(self, value, where):
        """[A, B] as two numbers within the limits, A ≤ B."""
        if _is_number(value):
            value = [value, value]
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ConfigError(f"{where}: expected [A, B] or one number, got {value!r}")
        a, b = (self._number(x, where) for x in value)
        if a > b:
            raise ConfigError(f"{where}: A = {a:g} > B = {b:g} (limits: {self.rule()})")
        for name, x in (("A", a), ("B", b)):
            if self.lo is not None and (x < self.lo or (self.lo_open and x == self.lo)):
                raise ConfigError(f"{where}: {name} = {x:g} is below the limit ({self.rule()})")
            if self.hi is not None and (x > self.hi or (self.hi_open and x == self.hi)):
                raise ConfigError(f"{where}: {name} = {x:g} is above the limit ({self.rule()})")
        if self.check is not None and (msg := self.check(a, b)):
            raise ConfigError(f"{where}: {msg} (limits: {self.rule()})")
        return [a, b]

    def draw(self, rng, value):
        return float(rng.uniform(value[0], value[1]))

    def describe(self):
        return f"number from [A, B], {self.rule()}"


@dataclass(frozen=True)
class IntRange(FloatRange):
    """An integer drawn from [A, B], each equally likely."""
    kind = "int"

    def _number(self, x, where):
        if not isinstance(x, int) or isinstance(x, bool):
            raise ConfigError(f"{where}: {x!r} is not an integer")
        return x

    def draw(self, rng, value):
        return int(rng.integers(value[0], value[1] + 1))

    def describe(self):
        return f"integer from [A, B], {self.rule()}"


@dataclass(frozen=True)
class Choice:
    """One option drawn from the allowed list, each equally likely."""
    options: tuple
    kind = "choice"

    def validate(self, value, where):
        """A non-empty list of known options, in the item's order. One option alone may be given without a list."""
        if isinstance(value, (str, int, float)) and not isinstance(value, bool):
            value = [value]
        if not isinstance(value, (list, tuple)) or not value:
            raise ConfigError(f"{where}: expected a non-empty list of options from {list(self.options)}")
        if any(isinstance(v, bool) for v in value):  # 1 == True in Python: a bool would match a number option
            raise ConfigError(f"{where}: true and false are not options; options are {list(self.options)}")
        unknown = [v for v in value if v not in self.options]
        if unknown:
            raise ConfigError(f"{where}: {unknown} not among the options {list(self.options)}")
        return [o for o in self.options if o in value]

    def draw(self, rng, value):
        return value[int(rng.integers(len(value)))]

    def describe(self):
        return f"one of {list(self.options)}"


@dataclass(frozen=True)
class Subset(Choice):
    """A non-empty subset of the allowed options ("одно или несколько"), each subset equally likely."""
    kind = "subset"

    def draw(self, rng, value):
        mask = int(rng.integers(1, 2 ** len(value)))  # bit i set: option i is in the subset
        return [o for i, o in enumerate(value) if mask >> i & 1]

    def describe(self):
        return f"one or more of {list(self.options)}"


@dataclass(frozen=True)
class Words:
    """A finite word list from the config, for example a dictionary of substances; min_len is its shortest length."""
    min_len: int = 1
    kind = "words"

    def validate(self, value, where):
        if not isinstance(value, (list, tuple)) or not all(isinstance(w, str) and w for w in value):
            raise ConfigError(f"{where}: expected a list of non-empty words")
        if len(set(value)) != len(value):
            raise ConfigError(f"{where}: the word list repeats a word")
        if len(value) < self.min_len:
            raise ConfigError(f"{where}: the word list needs at least {self.min_len} words, has {len(value)}")
        return list(value)

    def draw(self, rng, value, k=1):
        """k different words."""
        if k > len(value):
            raise ValueError(f"cannot draw {k} different words from a list of {len(value)}")
        return [value[i] for i in rng.choice(len(value), k, replace=False)]

    def describe(self):
        return f"word list, at least {self.min_len} words"
