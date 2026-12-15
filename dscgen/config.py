"""Configs: the protocol and dataset configs, which are the protocol with overrides.

The protocol is protocol/default.yaml (the base knobs) and one file per mutator, protocol/mutators/NNN-key.yaml (its
section, off), read in item order. A config has three sections:
  base       the allowed levels of each knob of the base plot (gen_data.factors draws them all)
  words      word lists shared by mutators, by name (substances: names of measured materials)
  mutators   per mutator key: on (true/false), p (share of the plots it is applied to) and its parameters
Configs are values: update(), only() and set() return a new config and leave the old one as it was.
"""
import copy
import re
from pathlib import Path

import yaml

from ._bench import PROTOCOL, generator, render
from .params import ConfigError, Words

PROTOCOL_MUTATORS = PROTOCOL.parent / "mutators"
KNOBS = {"noise": tuple(generator.NOISE_LEVELS), "baseline": tuple(generator.BASELINES),
         "event": tuple(generator.EVENTS), "convention": tuple(render.CONVENTIONS), "units": tuple(render.UNITS),
         "style": tuple(render.STYLES)}  # in the order gen_data.factors draws them


class _Loader(yaml.SafeLoader):
    """YAML 1.2-style scalars: booleans are only true and false (the key `on` stays a word); numbers are decimal
    (010 is ten; 0x10, 1_000 and 1:30 stay words, which a number parameter then rejects)."""


_BOOL, _INT, _FLOAT = "tag:yaml.org,2002:bool", "tag:yaml.org,2002:int", "tag:yaml.org,2002:float"
_Loader.yaml_implicit_resolvers = {k: [r for r in v if r[0] not in (_BOOL, _INT, _FLOAT)]
                                   for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()}
_Loader.add_implicit_resolver(_BOOL, re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF"))
_Loader.add_implicit_resolver(_INT, re.compile(r"^[-+]?[0-9]+$"), list("-+0123456789"))
_Loader.add_implicit_resolver(
    _FLOAT, re.compile(r"^(?:[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?|[-+]?\.(?:inf|Inf|INF)"
                       r"|\.(?:nan|NaN|NAN))$"), list("-+0123456789."))
_Loader.add_constructor(_INT, lambda loader, node: int(loader.construct_scalar(node)))
_Loader.add_constructor(_FLOAT, lambda loader, node: float(loader.construct_scalar(node).lower().replace(".inf", "inf")
                                                           .replace(".nan", "nan")))


def read_yaml(path):
    return yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_Loader)


def _registry():
    from . import MUTATORS
    return MUTATORS


def _knob_levels(name, value):
    if name not in KNOBS:
        raise ConfigError(f"base: unknown knob {name!r}; knobs are {list(KNOBS)}")
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)) or not value:
        raise ConfigError(f"base.{name}: expected a non-empty list of levels from {list(KNOBS[name])}")
    unknown = [v for v in value if v not in KNOBS[name]]
    if unknown:
        raise ConfigError(f"base.{name}: {unknown} not among the levels {list(KNOBS[name])}")
    return [v for v in KNOBS[name] if v in value]


def _mapping(value, where):
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConfigError(f"{where}: expected a mapping, got {type(value).__name__}")
    return value


class Config:
    """A validated config. update(), only() and set() check every value and return a new config."""

    def __init__(self):
        self.base = {k: list(v) for k, v in KNOBS.items()}
        self.mutators = {}
        self.words = {}    # name -> list of words, shared by mutators

    def update(self, d, where="config"):
        """A new config: this one overlaid by a dict with the layout of a config file. A mutator new to the config must
        be given in full; a rejected value raises ConfigError."""
        new = self.copy()
        d = _mapping(d, where)
        unknown = set(d) - {"base", "words", "mutators"}
        if unknown:
            raise ConfigError(f"{where}: unknown sections {sorted(unknown)}; expected 'base', 'words' and 'mutators'")
        for name, value in _mapping(d.get("words"), f"{where}: words").items():
            new.words[name] = Words().validate(value, f"{where}: words.{name}")
        for name, value in _mapping(d.get("base"), f"{where}: base").items():
            new.base[name] = _knob_levels(name, value)
        registry = _registry()
        for key, section in _mapping(d.get("mutators"), f"{where}: mutators").items():
            if key not in registry:
                raise ConfigError(f"{where}: unknown mutator {key!r}; known: {list(registry)}")
            m = registry[key]
            merged = {**new.mutators.get(key, {}), **m.validate(_mapping(section, f"{where}: {key}"))}
            missing = [s for s in ("on", "p", *m.params) if s not in merged]
            if missing:
                raise ConfigError(f"{where}: mutator {key!r} lacks {missing}")
            if m.check is not None and (msg := m.check(merged)):
                raise ConfigError(f"{key}: {msg}")
            new.mutators[key] = merged
        return new

    def only(self, keys):
        """A new config with exactly these mutators on and the rest off."""
        keys = [keys] if isinstance(keys, str) else list(keys)
        missing = [k for k in keys if k not in self.mutators]
        if missing:
            raise ConfigError(f"not in this config: {missing}")
        return self.update({"mutators": {k: {"on": k in keys} for k in self.mutators}})

    def set(self, section, **values):
        """A new config with values of one section set: a mutator key (on, p or parameters) or "base" (knob levels).
        Setting a parameter does not turn the mutator on. Example: cfg.set("jpeg", quality=[40, 90], p=0.5)."""
        if section == "base":
            return self.update({"base": values})
        return self.update({"mutators": {section: values}})

    def get(self, key):
        """The current settings of a mutator (or "base"), with the domain of each parameter in words."""
        if key == "base":
            return {name: {"value": list(v), "domain": f"one or more of {list(KNOBS[name])}"}
                    for name, v in self.base.items()}
        if key not in self.mutators:
            raise ConfigError(f"not in this config: {key!r}")
        m, s = _registry()[key], self.mutators[key]
        return {"number": m.number, "stage": m.stage, "on": s["on"], "p": s["p"],
                "params": {name: {"value": s[name], "domain": param.describe()} for name, param in m.params.items()}}

    def check(self, sample=0, first_seed=0, *, strict=False):
        """List the base knobs and all enabled mutators with their values and domains. Warnings consider only
        mutators that can apply together. With sample > 0, make that many plots in memory from first_seed and report
        layout warnings, the share skipped by PlotFailed and the time per plot. Use strict=True to count plots
        with unresolved layout warnings as skipped, as in generate(). Any other error stops the dry run."""
        lines = ["base: " + ", ".join(f"{k}={v}" for k, v in self.base.items())]
        registry = _registry()
        keys = self.on_keys()
        # Warnings also read other mutators' on flags. Keep the original settings for the listing and the dry run.
        never = {k: {"on": False} for k in keys if self.mutators[k]["p"] == 0}
        warn_cfg = self.update({"mutators": never}) if never else self
        reported = set()
        for key in keys:
            m, s = registry[key], self.mutators[key]
            lines.append(f"{m.number} {key} ({m.stage}), p = {s['p']:g}" + ("  NEVER APPLIED" if s["p"] == 0 else ""))
            lines += [f"  {name} = {s[name]}: {param.describe()}" for name, param in m.params.items()]
            if m.warn is not None and key not in never:
                for text in m.warn(warn_cfg.mutators[key], warn_cfg):
                    warning = (id(m.warn), text)  # several items can share a warning function
                    if warning not in reported:
                        reported.add(warning)
                        lines.append(f"  WARNING: {text}")
        if not keys:
            lines.append("no mutator on: the base plot")
        if sample > 0:
            lines += self.dry_run(sample, first_seed, strict=strict)
        return "\n".join(lines)

    def dry_run(self, sample, first_seed=0, *, strict=False):
        """Report skipped and flagged plots in a sample made in memory with the same policy as generate()."""
        import time
        from .pipeline import make_plot
        from .scene import PlotFailed
        if not isinstance(strict, bool):
            raise ValueError("strict must be True or False")
        failed, warned, examples = [], 0, {}
        start = time.perf_counter()
        for seed in range(first_seed, first_seed + sample):
            try:
                warnings = make_plot(self, seed, strict=strict).layout_warnings
            except PlotFailed as e:
                failed.append((seed, str(e)))
                continue
            warned += bool(warnings)
            for warning in warnings:
                examples.setdefault(warning["code"], (seed, warning["reason"]))
        ms = 1000 * (time.perf_counter() - start) / sample
        lines = [f"dry run: {sample} plots from seed {first_seed}: {len(failed)} skipped by PlotFailed "
                 f"({len(failed) / sample:.0%}), {warned} with layout warnings, {ms:.0f} ms per plot"]
        reasons = {}
        for seed, reason in failed:
            reasons.setdefault(reason, seed)
        lines += [f"  skipped, for example seed {seed}: {reason}" for reason, seed in list(reasons.items())[:3]]
        lines += [f"  layout warning, for example seed {seed}: {reason}"
                  for seed, reason in list(examples.values())[:3]]
        return lines

    def on_keys(self):
        return [k for k, s in self.mutators.items() if s["on"]]

    def copy(self):
        return copy.deepcopy(self)

    def to_dict(self):
        return {"base": copy.deepcopy(self.base), "words": copy.deepcopy(self.words),
                "mutators": copy.deepcopy(self.mutators)}

    def to_yaml(self):
        """YAML that any reader reads back the same: words such as on, no and off are quoted."""
        return yaml.safe_dump(self.to_dict(), allow_unicode=True, sort_keys=False, default_flow_style=None)

    def save(self, path):
        Path(path).write_text(self.to_yaml(), encoding="utf-8", newline="\n")

    @classmethod
    def from_dict(cls, d, where="config"):
        return cls().update(d, where)


def protocol_files():
    """(mutator, path) of every mutator's protocol file, in item order. Every registered mutator needs its file."""
    registry = _registry()
    by_key = {}
    for path in sorted(PROTOCOL_MUTATORS.glob("*.yaml")):
        match = re.fullmatch(r"(\d{3})-([a-z0-9-]+)", path.stem)
        m = registry.get(match.group(2)) if match else None
        if m is None or path.name != f"{m.number:03d}-{m.key}.yaml":
            raise ConfigError(f"{path}: expected NNN-key.yaml for a registered mutator (NNN its item number)")
        by_key[m.key] = path
    missing = [k for k in registry if k not in by_key]
    if missing:
        raise ConfigError(f"no protocol file in {PROTOCOL_MUTATORS} for {missing}")
    return [(registry[k], by_key[k]) for k in registry]


def load(*paths):
    """The protocol (protocol/default.yaml, then protocol/mutators/*.yaml in item order), overlaid in turn by each
    config file given. load("protocol/default.yaml") is the protocol itself."""
    cfg = Config.from_dict(read_yaml(PROTOCOL), str(PROTOCOL))
    for m, path in protocol_files():
        section = _mapping(read_yaml(path), str(path))
        if list(section) != [m.key]:
            raise ConfigError(f"{path}: expected one section, {m.key!r}")
        cfg = cfg.update({"mutators": section}, str(path))
    for path in paths:
        cfg = cfg.update(read_yaml(path), str(path))
    return cfg


def protocol_text():
    """The whole protocol as one YAML text, with its comments: default.yaml, then each mutator's file under
    `mutators:`."""
    parts = [PROTOCOL.read_text(encoding="utf-8").rstrip("\n"), "", "mutators:"]
    for _, path in protocol_files():
        parts += ["  " + line if line else "" for line in path.read_text(encoding="utf-8").rstrip("\n").splitlines()]
    return "\n".join(parts) + "\n"
