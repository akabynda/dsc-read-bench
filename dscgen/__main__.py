"""Command line of dscgen.

  python -X utf8 -m dscgen generate CONFIG N FIRST_SEED OUT_DIR [--workers 8]   write a dataset
  python -X utf8 -m dscgen check [CONFIG] [--sample 50]                       domains, warnings, a dry run
  python -X utf8 -m dscgen protocol                                           the whole protocol as one YAML file
CONFIG is a dataset config: overrides of the protocol (protocol/default.yaml and protocol/mutators/).
"""
import argparse
import sys
import time

from . import generate, load
from .config import protocol_text


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m dscgen", description="Synthetic DSC plots with mutators.")
    sub = ap.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate", help="write a dataset")
    g.add_argument("config")
    g.add_argument("n", type=int)
    g.add_argument("first_seed", type=int)
    g.add_argument("out_dir")
    g.add_argument("--workers", type=int, default=1)
    c = sub.add_parser("check", help="print the configured domains and known problems")
    c.add_argument("config", nargs="?")
    c.add_argument("--sample", type=int, default=0, help="make this many plots in memory and report the skipped share")
    c.add_argument("--first-seed", type=int, default=0)
    sub.add_parser("protocol", help="print the whole protocol as one YAML file")
    a = ap.parse_args(argv)
    if a.command == "protocol":
        sys.stdout.write(protocol_text())
    elif a.command == "check":
        print(load(*([a.config] if a.config else [])).check(a.sample, a.first_seed))
    else:
        cfg = load(a.config)
        t = time.time()
        out = generate(cfg, a.n, a.first_seed, a.out_dir, a.workers)
        print(f"{a.n} plots, mutators on: {cfg.on_keys() or 'none'}, in {time.time() - t:.0f} s -> {out}")


if __name__ == "__main__":
    main()
