"""Item 21, record-step: the recorded points are spaced a share of the width of the curve's narrowest event apart, the
share drawn from [A, B] for each curve; the drawn line joins them by straight lines. The curve's recording grid c.T is
replaced; the right answers stay the continuous curve's (the core computes them on its own 0.01 K grid), and the core
puts each labelled point on the noise-free polyline at its true temperature. The grid starts where the recording starts:
at the window's left edge on heating, and on cooling it ends at the right (hot) edge (c.T stays ascending). The
direction is read at order 10000, before item 25 cuts the grid and item 17 places jumps on it."""
import numpy as np

from ..mutator import Mutator
from ..params import FloatRange
from ..recording import MAX_POINTS, covering_step, intervals, step_limits
from ..scene import PlotFailed


def record_grid(start, width, spacing, direction="heating"):
    """Temperatures `spacing` apart within [start, start + width], strictly ascending, anchored at the recording's
    start: `start` on heating, `start + width` on cooling."""
    n = int(np.floor(intervals(width, spacing))) + 1
    if n > MAX_POINTS:
        raise PlotFailed(f"a recording step of {spacing:.3g} K would give {n} points in {width:g} K")
    k = spacing * np.arange(n)
    return start + width - k[::-1] if direction == "cooling" else start + k


def apply(scene, m):
    w = scene.window
    for c in scene.curves:
        # c.events: a curve with no drawn event has the one drawn for the sizes, as the noise size takes it (item 18)
        narrowest = min(ev.p["width_K"] for ev in c.events)
        limits = step_limits(w.width, narrowest, m.settings["step"], MAX_POINTS)
        scene.rules.constrain("record-step", "step", m.settings["step"], limits,
                              f"Keep at most {MAX_POINTS} recorded points", curve=c.index)
        share = m.mutator.params["step"].draw(m.rng, limits)
        required = c.info.get("record-step", {}).get("required_K")
        if required:
            share, band = covering_step(w.width, narrowest, limits, share, required[0], c.index)
            scene.rules.constrain("record-step", "step", limits, band,
                                  "Cover every 2% span in whole intervals", curve=c.index)
        m.record("step", share)
        spacing = share * narrowest
        c.T = record_grid(w.start, w.width, spacing, c.direction)
        m.record("spacing_K", spacing, into=c)


MUTATOR = Mutator(
    number=21, _stream_id=27, key="record-step", stage="curve", title="Recording step", apply=apply, order=10_000,
    params={"step": FloatRange(lo=0, hi=0.5, lo_open=True)},
)
