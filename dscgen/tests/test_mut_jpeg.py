"""Item 160, jpeg."""
import csv
import io

import numpy as np
import pytest
from PIL import Image

from dscgen import ConfigError, generate, load, make_plot


def cfg_with(quality):
    return load().only(["jpeg"]).set("jpeg", quality=quality)


def test_saved_as_jpeg_with_the_drawn_quality(tmp_path):
    out = generate(cfg_with([20, 90]), 6, 400, tmp_path / "set")
    rows = list(csv.DictReader(open(out / "labels.csv", encoding="utf-8")))
    assert [r["path"] for r in rows] == [f"0/{s}.jpg" for s in range(400, 406)]
    for seed in range(400, 406):
        s = make_plot(cfg_with([20, 90]), seed)
        (q,) = s.runs["jpeg"].values["quality"]
        assert 20 <= q <= 90 and s.image.save_kw == {"quality": q}
        data = (out / "0" / f"{seed}.jpg").read_bytes()
        assert data == s.output and data[:2] == b"\xff\xd8"
        img = Image.open(io.BytesIO(data))
        base = make_plot(load(), seed)
        assert img.format == "JPEG" and img.size == Image.open(io.BytesIO(base.output)).size
        assert np.array_equal(s.image.xy, base.image.xy)  # no pixel moves


def test_quality_sets_the_loss():
    seed = 7
    png = np.asarray(Image.open(io.BytesIO(make_plot(load(), seed).output)).convert("RGB"), float)
    err = {}
    for q in (6, 95):
        s = make_plot(cfg_with([q, q]), seed)
        err[q] = np.abs(np.asarray(Image.open(io.BytesIO(s.output)), float) - png).mean()
    assert err[95] < 1 < err[6]


def test_limits():
    for bad in ([0, 50], [50, 101], [60, 40], [10.5, 20]):
        with pytest.raises(ConfigError):
            cfg_with(bad)
