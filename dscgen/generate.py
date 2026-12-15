"""Write each image once, with its event rows and complete plot record."""
import csv
import json
import os
import platform
import subprocess
import sys
from collections import deque
from contextlib import ExitStack, closing
from multiprocessing import Pool
from pathlib import Path

import matplotlib
import numpy as np
import PIL
import scipy
import yaml

from ._bench import REPO
from .chain import ordered_keys
from .config import Config
from .labels import columns, record, rows
from .pipeline import check_seed, make_plot
from .scene import PlotFailed

FAILED_COLUMNS = ["seed", "reason"]


def _write_atomic(path, data):
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _make_files(job):
    """In a worker: one plot and its image, written atomically. Returns ("ok", label rows, record), or
    ("failed", seed, reason) for a plot that cannot be made (PlotFailed). Any other exception stops the run."""
    cfg_dict, seed, out, strict = job
    from . import MUTATORS
    try:
        scene = make_plot(Config.from_dict(cfg_dict), seed, strict=strict)
        rel = f"{seed // 1000}/{seed}{scene.image.ext}"
        plot_rows, rec = rows(scene, rel, columns(MUTATORS)), record(scene, rel)
        path = Path(out) / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(path, scene.output)
        return "ok", plot_rows, rec
    except PlotFailed as e:
        return "failed", seed, str(e)


def _results(jobs, workers):
    """Yield in seed order. Bound queued and completed jobs even when the first one is slow."""
    if workers <= 1:
        yield from map(_make_files, jobs)
        return
    with Pool(workers) as pool:
        pending = deque()
        for job in jobs:
            pending.append(pool.apply_async(_make_files, (job,)))
            if len(pending) == 2 * workers:
                yield pending.popleft().get()
        while pending:
            yield pending.popleft().get()


def _write_records(results, files, cols):
    labels = csv.DictWriter(files["labels.csv"], cols)
    labels.writeheader()
    errors = csv.writer(files["failed.csv"])
    errors.writerow(FAILED_COLUMNS)
    written, failed, warned, first_failure = 0, 0, 0, None
    for result in results:
        if result[0] == "failed":
            _, seed, reason = result
            errors.writerow((seed, reason))
            if not failed:
                first_failure = f"seed {seed}: {reason}"
            failed += 1
            continue
        _, plot_rows, rec = result
        labels.writerows(plot_rows)
        files["plots.jsonl"].write(json.dumps(rec, ensure_ascii=False) + "\n")
        written += 1
        warned += bool(rec["layout_warnings"])
    return written, failed, warned, first_failure


def versions():
    """Package versions and the repository commit, for the record of a run."""
    try:
        commit = subprocess.run(["git", "-C", str(REPO), "describe", "--always", "--dirty"], capture_output=True,
                                text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__,
            "scipy": scipy.__version__, "matplotlib": matplotlib.__version__, "pillow": PIL.__version__,
            "pyyaml": yaml.__version__, "repo_commit": commit}


def generate(cfg, n, first_seed, out_dir, workers=1, *, strict=False):
    """Plots for seeds first_seed .. first_seed + n - 1, written to out_dir, which must be new or empty:
      <shard>/<seed>.png or .jpg (shard = seed // 1000), labels.csv (one row per event),
      plots.jsonl (one record per image, including images without events),
      failed.csv (seed and reason), config.yaml and run.json (arguments, versions, chain and counts).
    Save plots with unresolved layout warnings by default. With strict=True, skip them as PlotFailed.
    A plot that cannot be made (PlotFailed) is skipped: no image, no row, no record line; the count is printed at the
    end. If every plot fails, the run raises PlotFailed. Any other exception stops the run with its traceback.
    Files appear under their final names only when complete. Returns the output folder."""
    from . import MUTATORS
    if not isinstance(strict, bool):
        raise ValueError("strict must be True or False")
    check_seed(first_seed)
    check_seed(first_seed + n - 1)
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; give a new folder")
    out.mkdir(parents=True, exist_ok=True)
    cfg_dict = cfg.to_dict()
    Config.from_dict(cfg_dict)  # the config written is a valid one
    _write_atomic(out / "config.yaml", cfg.to_yaml().encode("utf-8"))
    run = {"n": n, "first_seed": first_seed, "workers": workers, "strict": strict,
           "ordered_keys": ordered_keys(MUTATORS),
           "mutators_on": ordered_keys(MUTATORS, cfg.on_keys()), "versions": versions()}
    jobs = ((cfg_dict, seed, str(out), strict) for seed in range(first_seed, first_seed + n))
    names = ("labels.csv", "plots.jsonl", "failed.csv")
    try:
        with ExitStack() as stack:
            files = {name: stack.enter_context((out / f"{name}.tmp").open("w", newline="", encoding="utf-8"))
                     for name in names}
            with closing(_results(jobs, workers)) as results:
                written, failed, warned, first_failure = _write_records(results, files, columns(MUTATORS))
        for name in names:
            os.replace(out / f"{name}.tmp", out / name)
        run.update(written=written, failed=failed, warned=warned)
        _write_atomic(out / "run.json", json.dumps(run, indent=2, ensure_ascii=False).encode("utf-8"))
    except BaseException:
        for tmp in out.rglob("*.tmp"):
            tmp.unlink(missing_ok=True)
        raise
    if failed and failed == n:
        raise PlotFailed(f"all {n} plots failed; the first: {first_failure}")
    if failed:
        print(f"{failed} of {n} plots skipped; their seeds and reasons are in {out / 'failed.csv'}")
    if warned:
        print(f"{warned} of {written} saved plots with layout warnings. See {out / 'plots.jsonl'}")
    return out
