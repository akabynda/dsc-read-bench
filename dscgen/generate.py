"""Write a dataset: images, labels.csv, plots.jsonl, failed.csv, the config used and the run's versions."""
import csv
import io
import json
import os
import platform
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib
import numpy as np
import PIL
import scipy
import yaml

from ._bench import REPO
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
    cfg_dict, seed, out = job
    from . import MUTATORS
    try:
        scene = make_plot(Config.from_dict(cfg_dict), seed)
        rel = f"{seed // 1000}/{seed}{scene.image.ext}"
        plot_rows, rec = rows(scene, rel, columns(MUTATORS)), record(scene, rel)
        path = Path(out) / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(path, scene.output)
        return "ok", plot_rows, rec
    except PlotFailed as e:
        return "failed", seed, str(e)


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


def generate(cfg, n, first_seed, out_dir, workers=1):
    """Plots for seeds first_seed .. first_seed + n - 1, written to out_dir, which must be new or empty:
      <shard>/<seed>.png or .jpg (shard = seed // 1000), labels.csv (one row per drawn event),
      plots.jsonl (one record per plot), failed.csv (seed and reason of each plot that could not be made),
      config.yaml (the config used) and run.json (arguments and versions).
    A plot that cannot be made (PlotFailed) is skipped: no image, no row, no record line; the count is printed at the
    end. If every plot fails, the run raises PlotFailed. Any other exception stops the run with its traceback.
    Files appear under their final names only when complete. Returns the output folder."""
    from . import MUTATORS
    check_seed(first_seed)
    check_seed(first_seed + n - 1)
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; give a new folder")
    out.mkdir(parents=True, exist_ok=True)
    cfg_dict = cfg.to_dict()
    Config.from_dict(cfg_dict)  # the config written is a valid one
    _write_atomic(out / "config.yaml", cfg.to_yaml().encode("utf-8"))
    run = {"n": n, "first_seed": first_seed, "workers": workers, "mutators_on": cfg.on_keys(), "versions": versions()}
    _write_atomic(out / "run.json", json.dumps(run, indent=2, ensure_ascii=False).encode("utf-8"))
    jobs = [(cfg_dict, seed, str(out)) for seed in range(first_seed, first_seed + n)]
    cols = columns(MUTATORS)
    labels_tmp, plots_tmp = out / "labels.csv.tmp", out / "plots.jsonl.tmp"
    failed = []
    try:
        with (open(labels_tmp, "w", newline="", encoding="utf-8") as fl,
              open(plots_tmp, "w", encoding="utf-8", newline="\n") as fp):
            writer = csv.DictWriter(fl, cols)
            writer.writeheader()

            def write(result):
                if result[0] == "failed":
                    failed.append({"seed": result[1], "reason": result[2]})
                    return
                writer.writerows(result[1])
                fp.write(json.dumps(result[2], ensure_ascii=False) + "\n")

            if workers <= 1:
                for job in jobs:
                    write(_make_files(job))
            else:
                with Pool(workers) as pool:
                    for result in pool.imap(_make_files, jobs, chunksize=max(1, min(32, n // (4 * workers)))):
                        write(result)
        buf = io.StringIO(newline="")
        failed_writer = csv.DictWriter(buf, FAILED_COLUMNS)
        failed_writer.writeheader()
        failed_writer.writerows(failed)
        _write_atomic(out / "failed.csv", buf.getvalue().encode("utf-8"))
    except BaseException:
        for tmp in out.rglob("*.tmp"):
            tmp.unlink(missing_ok=True)
        raise
    os.replace(labels_tmp, out / "labels.csv")
    os.replace(plots_tmp, out / "plots.jsonl")
    if failed and len(failed) == n:
        raise PlotFailed(f"all {n} plots failed; the first: seed {failed[0]['seed']}: {failed[0]['reason']}")
    if failed:
        print(f"{len(failed)} of {n} plots skipped; their seeds and reasons are in {out / 'failed.csv'}")
    return out
