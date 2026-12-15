"""Command line of dscgen.

  python -X utf8 -m dscgen generate CONFIG N FIRST_SEED OUT_DIR [--workers 8] [--strict]   write a dataset
  python -X utf8 -m dscgen check [CONFIG] [--sample 50] [--strict]             domains, warnings, a dry run
  python -X utf8 -m dscgen geometry [CONFIG] [--sample N] [--first-seed S] [--details]   inspect layouts
  python -X utf8 -m dscgen protocol                                           the whole protocol as one YAML file
CONFIG is a dataset config: overrides of the protocol (protocol/default.yaml and protocol/mutators/).
"""
import argparse
import json
import sys
import time

from . import generate, inspect_geometry, load
from .config import protocol_text
from .geometry_summary import summarize
from .pipeline import check_seed


def _geometry(parser, args):
    if args.sample < 1:
        parser.error("--sample must be positive")
    try:
        check_seed(args.first_seed)
        check_seed(args.first_seed + args.sample - 1)
    except ValueError as exc:
        parser.error(str(exc))

    cfg = load(args.config) if args.config else load()
    seeds = range(args.first_seed, args.first_seed + args.sample)
    reports = (inspect_geometry(cfg, seed) for seed in seeds)
    if args.details:
        errors = 0
        for report in reports:
            print(json.dumps(report, allow_nan=False), flush=True)
            errors += report["status"] == "error"
    else:
        summary = summarize(reports)
        print(json.dumps(summary, allow_nan=False))
        errors = summary["counts"]["error"]
    if errors:
        parser.exit(1)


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
    c.add_argument("--sample", type=int, default=0, help="make this many plots in memory and report skips and warnings")
    c.add_argument("--first-seed", type=int, default=0)
    for parser in (g, c):
        parser.add_argument("--strict", action="store_true", help="skip plots with unresolved layout warnings")
    geo = sub.add_parser("geometry", help="inspect layouts before image processing and print a JSON summary")
    geo.add_argument("config", nargs="?")
    geo.add_argument("--sample", type=int, default=1, help="number of consecutive seeds (default 1)")
    geo.add_argument("--first-seed", type=int, default=0, help="first seed to inspect (default 0)")
    geo.add_argument("--details", action="store_true", help="print one full JSON report per seed instead of a summary")
    sub.add_parser("protocol", help="print the whole protocol as one YAML file")
    a = ap.parse_args(argv)
    if a.command == "protocol":
        sys.stdout.write(protocol_text())
    elif a.command == "check":
        print(load(*([a.config] if a.config else [])).check(a.sample, a.first_seed, strict=a.strict))
    elif a.command == "geometry":
        _geometry(geo, a)
    else:
        cfg = load(a.config)
        t = time.time()
        out = generate(cfg, a.n, a.first_seed, a.out_dir, a.workers, strict=a.strict)
        print(f"{a.n} seeds, mutators on: {cfg.on_keys() or 'none'}, in {time.time() - t:.0f} s -> {out}")


if __name__ == "__main__":
    main()
