"""The mutator interface and the registry of the mutators in dscgen/mutators/."""
import importlib
import pkgutil
from dataclasses import dataclass, field
from typing import Callable

from . import streams
from .params import ConfigError

STAGES = ("plot", "events", "curve", "layout", "draw", "image")
# Steps of the image stage, in order. The page is put together first: a text under the picture, lines of text beside
# it, another picture beside it, a small line along an edge, a frame round everything, white added or cut at the edges;
# then the picture is turned or stretched, its resolution lowered, made black and white, given specks, and encoded.
IMAGE_STEPS = ("caption", "page text", "neighbour", "footer", "border", "margins",
               "geometry", "resolution", "black-and-white", "specks", "jpeg")


@dataclass(frozen=True)
class Mutator:
    """One item of the list. `apply(scene, m)` runs once per plot it is applied to, at its stage: after the core has set
    that stage's defaults and before the core carries them out (see pipeline.py). `m` is a MutatorRun.
    `check(settings)` may reject combinations of parameter values that the limits of each parameter cannot express.
    `warn(settings, cfg)` may return texts on settings known not to work, for Config.check(); it rejects nothing.
    `columns` are label columns the mutator adds, filled from scene.extra, curve.extra or event.extra; every registered
    mutator's columns are in every labels.csv. In a figure with panels every panel runs the mutators of the stages
    before image on its own streams; a `shared` one runs on the plot's own streams in every panel, so it is applied
    in all panels or none and draws the same values (for the look and the fonts). Image-stage mutators run once, on
    the whole figure."""
    number: int
    key: str
    stage: str
    params: dict
    apply: Callable
    title: str = ""
    order: float | None = None  # order within the stage; default: the item number
    check: Callable | None = None
    warn: Callable | None = None
    columns: tuple = ()         # label columns it adds
    image_step: str | None = None  # image stage: its step of IMAGE_STEPS; none runs after every step
    shared: bool = False        # in a figure with panels: the same draws in every panel (the plot's own streams)
    _stream_id: int | None = field(default=None, repr=False, kw_only=True)  # fixed entropy, independent of item order

    def __post_init__(self):
        if not isinstance(self.number, int) or isinstance(self.number, bool):
            raise ValueError(f"mutator {self.key}: expected an integer item number")
        if self.order is not None and (type(self.order) not in (int, float) or self.order != self.order):
            raise ValueError(f"mutator {self.key}: order must be a number other than NaN")
        if self.stage not in STAGES:
            raise ValueError(f"mutator {self.key}: unknown stage {self.stage!r}, expected one of {STAGES}")
        if self.image_step is not None and (self.stage != "image" or self.image_step not in IMAGE_STEPS):
            raise ValueError(f"mutator {self.key}: image_step {self.image_step!r} needs stage 'image' and one of "
                             f"{IMAGE_STEPS}")
        for reserved in ("on", "p"):
            if reserved in self.params:
                raise ValueError(f"mutator {self.key}: parameter name {reserved!r} is reserved")

    @property
    def run_order(self):
        """The chain's sorting key. Unique item numbers break every tie, including infinite priorities."""
        step = IMAGE_STEPS.index(self.image_step) if self.image_step is not None else len(IMAGE_STEPS)
        return (STAGES.index(self.stage), step, self.number if self.order is None else self.order, self.number)

    def validate(self, section, where=None):
        """The section of the config for this mutator, checked against the limits: {"on", "p", params...}."""
        where = where or self.key
        unknown = set(section) - {"on", "p", *self.params}
        if unknown:
            raise ConfigError(f"{where}: unknown settings {sorted(unknown)}; parameters are {list(self.params)}")
        out = {}
        if "on" in section:
            if not isinstance(section["on"], bool):
                raise ConfigError(f"{where}.on: expected true or false, got {section['on']!r}")
            out["on"] = section["on"]
        if "p" in section:
            p = section["p"]
            if not isinstance(p, (int, float)) or isinstance(p, bool) or not 0 <= p <= 1:
                raise ConfigError(f"{where}.p: expected a share from 0 to 1, got {p!r}")
            out["p"] = float(p)
        for name, param in self.params.items():
            if name in section:
                out[name] = param.validate(section[name], f"{where}.{name}")
        return out

    def describe(self):
        return {name: param.describe() for name, param in self.params.items()}


@dataclass
class MutatorRun:
    """A mutator on one plot: its own random streams, the configured values, and the record of what it drew."""
    mutator: Mutator
    settings: dict
    seed: int
    applied: bool = False
    values: dict = field(default_factory=dict)

    def __post_init__(self):
        stream_id = self.mutator._stream_id
        if stream_id is None:  # stand-alone test mutators outside the registry
            stream_id = self.mutator.number
        self.rng = streams.mutator_values(self.seed, stream_id)
        self.applied = bool(streams.mutator_applied(self.seed, stream_id).random() < self.settings["p"])

    def draw(self, name, k=None, into=None):
        """One value of parameter `name` from its configured domain (k different words for a word list), recorded as
        record() does."""
        param = self.mutator.params[name]
        value = param.draw(self.rng, self.settings[name], k) if k is not None else param.draw(self.rng,
                                                                                               self.settings[name])
        self.record(name, value, into)
        return value

    def record(self, name, value, into=None):
        """Keep a drawn value for the per-plot record, in the order drawn: in the mutator's own values, or with
        into=event (or curve) in that object's info under the mutator's key. Values drawn for an event inside
        event_drawn go into=event, so the record keeps those of the events kept and not of discarded redraws."""
        target = self.values if into is None else into.info.setdefault(self.mutator.key, {})
        target.setdefault(name, []).append(value)


def discover():
    """Every mutator file in dscgen/mutators/, by item number. A file holds one MUTATOR, named after its key. A label
    column may be declared once, and not with the name of a core column."""
    from . import mutators as package
    found = {}
    numbers = {}
    stream_ids = set()
    for info in pkgutil.iter_modules(package.__path__):
        if info.name.startswith("_"):
            continue
        module = importlib.import_module(f"{package.__name__}.{info.name}")
        m = getattr(module, "MUTATOR", None)
        if not isinstance(m, Mutator):
            raise ImportError(f"dscgen/mutators/{info.name}.py has no MUTATOR")
        if m.key.replace("-", "_") != info.name:
            raise ImportError(f"dscgen/mutators/{info.name}.py holds mutator {m.key!r}; name the file after its key")
        if m.number in numbers:
            raise ImportError(f"item {m.number} is defined twice: {numbers[m.number]} and {m.key}")
        numbers[m.number] = m.key
        if m._stream_id is None or m._stream_id in stream_ids:
            raise ImportError(f"mutator {m.key}: missing or duplicate random stream")
        stream_ids.add(m._stream_id)
        found[m.key] = m
    found = dict(sorted(found.items(), key=lambda kv: kv[1].number))
    check_columns(found.values())
    return found


def check_columns(mutators):
    """Each label column is declared once, and none has the name of a core column."""
    from .labels import CORE_COLUMNS
    owners = {col: "the core" for col in CORE_COLUMNS}
    for m in mutators:
        for col in m.columns:
            if col in owners:
                raise ImportError(f"label column {col!r} of {m.key} is already declared by {owners[col]}")
            owners[col] = m.key
