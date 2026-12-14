"""dscgen: synthetic DSC plots from the benchmark's generator, with mutators that can be turned on one by one.

    from dscgen import MUTATORS, load, generate
    cfg = load().only(["event-number", "jpeg"]).set("jpeg", quality=[40, 90])
    generate(cfg, n=100, first_seed=1_000_000, out_dir="sets/demo", workers=8)

See dscgen/README.md.
"""
from .config import Config, load
from .mutator import discover
from .params import ConfigError
from .scene import PlotFailed

MUTATORS = discover()  # key -> Mutator, by item number

from .generate import generate  # noqa: E402
from .geometry import inspect_geometry  # noqa: E402
from .pipeline import make_plot  # noqa: E402

__all__ = ["MUTATORS", "Config", "ConfigError", "PlotFailed", "generate", "inspect_geometry", "load", "make_plot"]
